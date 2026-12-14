import { useState, useEffect, useRef } from 'react';
import {
  Plus,
  Trash2,
  Send,
  Square,
  Sparkles,
  Bot,
  User,
  SlidersHorizontal,
  MessageSquare,
  Paperclip,
  FileText,
  Loader2,
  AlertTriangle
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';

import { CHAT_MODELS, DEFAULT_CHAT_MODEL_KEY, EMBEDDING_MODEL, resolveModel } from './lib/config.js';
import { chunkText } from './lib/chunking.js';
import { buildChatMessages, topK } from './lib/retrieval.js';
import {
  addChunks,
  addMessage,
  createSession,
  deleteSession,
  getChunks,
  listDocuments,
  listMessages,
  listSessions,
} from './lib/db.js';
import { extractText } from './lib/documents.js';
import { embedDocuments, embedQuery } from './lib/embeddings.js';
import { interruptGeneration, streamChat } from './lib/llm.js';
import { detectWebGPU } from './lib/webgpu.js';

const formatGB = (mb) => (mb ? `~${(mb / 1024).toFixed(1)} GB` : '');

// Errors can come back from the WebLLM worker as DOMExceptions or plain objects.
function describeError(error) {
  const text = error?.message || String(error);
  if (/quota/i.test(text)) {
    return 'Your browser does not have enough storage space to cache this model. Free up disk space or pick a smaller model.';
  }
  if (/device (was )?lost|out of memory/i.test(text)) {
    return 'The GPU ran out of memory. Try a smaller model or close other GPU-heavy tabs, then send the message again.';
  }
  return text || 'The model failed to generate an answer.';
}

export default function App() {
  // State variables
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [selectedModelKey, setSelectedModelKey] = useState(DEFAULT_CHAT_MODEL_KEY);
  const [systemPrompt, setSystemPrompt] = useState('You are a helpful, concise AI coding assistant.');
  const [showSettings, setShowSettings] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [sessionDocuments, setSessionDocuments] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);
  const [gpu, setGpu] = useState({ checked: false, supported: false, f16: false, reason: null });
  // Progress of model downloads / retrieval shown while the assistant prepares an answer.
  const [status, setStatus] = useState(null);

  // Ref for auto-scrolling
  const messagesEndRef = useRef(null);

  // Chat models offered by WebLLM for this GPU (q4f16 when supported, q4f32 otherwise)
  const models = CHAT_MODELS.map((model) => resolveModel(model, gpu.f16));
  const selectedModel = models.find((m) => m.key === selectedModelKey) ?? models[0];

  // ------------------------------------
  // 1. Initial Load
  // ------------------------------------
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const [gpuInfo, storedSessions] = await Promise.all([detectWebGPU(), listSessions()]);
      if (cancelled) return;
      setGpu({ checked: true, ...gpuInfo });
      setSessions(storedSessions);
      if (storedSessions.length > 0) setActiveSessionId(storedSessions[0].id);
    })();
    return () => { cancelled = true; };
  }, []);

  // Load messages and documents whenever the active session changes
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const [storedMessages, documents] = activeSessionId
        ? await Promise.all([listMessages(activeSessionId), listDocuments(activeSessionId)])
        : [[], []];
      if (cancelled) return;
      setMessages(storedMessages);
      setSessionDocuments(documents);
    })();
    return () => { cancelled = true; };
  }, [activeSessionId]);

  // Auto scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isGenerating, status]);

  // ------------------------------------
  // 2. Sessions & Documents (IndexedDB)
  // ------------------------------------
  const handleFileUpload = async (e) => {
    const fileInput = e.target;
    const file = fileInput.files?.[0];
    if (!file || !activeSessionId || isUploading) return;

    const sessionId = activeSessionId;
    setIsUploading(true);
    setUploadStatus('Reading file...');

    try {
      // 1. Extract text from the PDF/Text file
      const text = await extractText(file);
      // 2. Split text into chunks
      const chunks = chunkText(text);
      if (chunks.length === 0) {
        throw new Error('No readable text could be extracted from this file.');
      }
      // 3. Generate embeddings in a Web Worker
      setUploadStatus(`Vectorizing 0/${chunks.length}...`);
      const vectors = await embedDocuments(chunks, {
        onProgress: (done, total) => setUploadStatus(`Vectorizing ${done}/${total}...`),
        onModelProgress: (progress) =>
          setUploadStatus(`Downloading embedding model ${Math.round(progress)}%...`),
      });
      // 4. Save to IndexedDB
      await addChunks(
        sessionId,
        file.name,
        EMBEDDING_MODEL.id,
        chunks.map((content, i) => ({ content, embedding: vectors[i] })),
      );
      setSessionDocuments(await listDocuments(sessionId));
    } catch (error) {
      console.error('Error processing file:', error);
      alert(`Failed to process ${file.name}: ${error.message}`);
    } finally {
      setIsUploading(false);
      setUploadStatus(null);
      // Clear file input
      fileInput.value = '';
    }
  };

  const handleCreateSession = async () => {
    const title = prompt('Enter chat session title:', 'New Conversation');
    if (!title || !title.trim()) return;

    const newSession = await createSession(title.trim());
    setSessions((prev) => [newSession, ...prev]);
    setActiveSessionId(newSession.id);
  };

  const handleDeleteSession = async (e, sessionId) => {
    e.stopPropagation(); // Avoid triggering active session selection
    if (!confirm('Are you sure you want to delete this chat thread?')) return;

    await deleteSession(sessionId);
    const updated = sessions.filter((s) => s.id !== sessionId);
    setSessions(updated);
    if (activeSessionId === sessionId) {
      setActiveSessionId(updated.length > 0 ? updated[0].id : null);
    }
  };

  // ------------------------------------
  // 3. Streaming Chat Engine (WebLLM + RAG)
  // ------------------------------------
  const handleSendMessage = async () => {
    const text = input.trim();
    if (!text || !activeSessionId || isGenerating || !selectedModel) return;
    if (!gpu.supported) {
      alert('This browser cannot run the chat model because WebGPU is not available. Try a recent Chrome or Edge on desktop.');
      return;
    }

    const sessionId = activeSessionId;
    // Error notices shown in the chat are not part of the conversation
    const history = messages.filter((m) => !m.content.startsWith('⚠️'));
    setInput('');

    // Show the user message and an empty assistant placeholder to stream into
    setMessages((prev) => [...prev, { role: 'user', content: text }, { role: 'assistant', content: '' }]);
    setIsGenerating(true);

    const updateAssistant = (content) =>
      setMessages((prev) => {
        const updated = [...prev];
        updated[updated.length - 1] = { role: 'assistant', content };
        return updated;
      });

    let partialContent = '';
    try {
      await addMessage(sessionId, 'user', text);

      // 1. Retrieve the most similar chunks if this session has documents
      let contextChunks = [];
      const chunks = await getChunks(sessionId, EMBEDDING_MODEL.id);
      if (chunks.length > 0) {
        setStatus({ text: 'Searching your documents...' });
        const queryVector = await embedQuery(text, {
          onModelProgress: (progress) =>
            setStatus({ text: 'Downloading embedding model...', progress: progress / 100 }),
        });
        contextChunks = topK(queryVector, chunks);
      }

      // 2. Build the prompt (system + recent history + context-injected question)
      const chatMessages = buildChatMessages({ systemPrompt, history, question: text, contextChunks });

      // 3. Stream tokens from the in-browser model (downloads it on first use)
      setStatus({ text: `Loading ${selectedModel.label}...` });
      for await (const token of streamChat(selectedModel.id, chatMessages, {
        onProgress: (report) => setStatus({ text: report.text, progress: report.progress }),
      })) {
        if (!partialContent) setStatus(null);
        partialContent += token;
        updateAssistant(partialContent);
      }
    } catch (error) {
      console.error('Error during generation:', error);
      updateAssistant(`${partialContent}${partialContent ? '\n\n' : ''}⚠️ ${describeError(error)}`);
    } finally {
      // Persist whatever was generated, including a stopped answer
      if (partialContent) await addMessage(sessionId, 'assistant', partialContent);
      setStatus(null);
      setIsGenerating(false);
    }
  };

  const handleStopGeneration = () => {
    interruptGeneration();
  };

  const handleQuickPrompt = (promptText) => {
    setInput(promptText);
  };

  // ------------------------------------
  // 4. Render UI
  // ------------------------------------
  return (
    <div className="flex h-screen bg-slate-950 text-slate-100 font-sans overflow-hidden">
      
      {/* SIDEBAR: Session Thread History */}
      <aside className="w-72 bg-slate-900 border-r border-slate-800 flex flex-col shrink-0">
        {/* App Logo */}
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="w-6 h-6 text-violet-500 animate-pulse" />
            <span className="font-bold text-lg tracking-wider bg-gradient-to-r from-violet-400 to-indigo-400 bg-clip-text text-transparent">
              LocalMind
            </span>
          </div>
          <span
            className={`text-[10px] px-2 py-0.5 rounded font-mono ${
              !gpu.checked || gpu.supported ? 'bg-slate-800 text-slate-400' : 'bg-amber-950 text-amber-400'
            }`}
            title={gpu.reason || 'Models run on your GPU through WebGPU'}
          >
            {!gpu.checked ? 'GPU...' : gpu.supported ? 'WebGPU' : 'No WebGPU'}
          </span>
        </div>

        {/* New Chat Button */}
        <div className="p-4">
          <button
            onClick={handleCreateSession}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-violet-600 hover:bg-violet-500 font-medium text-white transition-all shadow-lg hover:shadow-violet-600/20 active:scale-[0.98]"
          >
            <Plus className="w-5 h-5" />
            New Chat
          </button>
        </div>

        {/* Sessions List */}
        <div className="flex-1 overflow-y-auto px-2 space-y-1">
          {sessions.length === 0 ? (
            <div className="text-center py-8 text-slate-500 text-sm">
              No chats yet. Create one!
            </div>
          ) : (
            sessions.map(session => (
              <div
                key={session.id}
                onClick={() => !isGenerating && setActiveSessionId(session.id)}
                className={`group flex items-center justify-between px-3 py-3 rounded-lg cursor-pointer transition-all ${
                  activeSessionId === session.id 
                    ? 'bg-slate-800/80 border-l-4 border-violet-500 text-white font-medium'
                    : 'text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
                }`}
              >
                <div className="flex items-center gap-2.5 overflow-hidden">
                  <MessageSquare className="w-4 h-4 shrink-0 opacity-70" />
                  <span className="truncate text-sm">{session.title}</span>
                </div>
                <button
                  onClick={(e) => handleDeleteSession(e, session.id)}
                  disabled={isGenerating}
                  className="opacity-0 group-hover:opacity-100 hover:text-red-400 p-1 rounded transition-all hover:bg-slate-700 disabled:opacity-30"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))
          )}
        </div>

        {/* Sidebar Footer: Model and Prompts configuration button */}
        <div className="p-4 border-t border-slate-800 bg-slate-950/40">
          <button
            onClick={() => setShowSettings(!showSettings)}
            className="w-full flex items-center justify-between text-sm text-slate-400 hover:text-slate-200 p-2 rounded-lg hover:bg-slate-800/50 transition-all"
          >
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4" />
              <span>Prompt & Settings</span>
            </div>
            <span className="text-xs bg-slate-800 text-slate-400 px-1.5 py-0.5 rounded">
              {showSettings ? 'Hide' : 'Show'}
            </span>
          </button>
        </div>
      </aside>

      {/* MAIN SCREEN AREA */}
      <main className="flex-1 flex flex-col min-w-0 bg-slate-950">
        
        {/* TOP NAVBAR HEADER */}
        <header className="h-16 border-b border-slate-900 flex items-center justify-between px-6 bg-slate-950/50 backdrop-blur shrink-0">
          <div className="flex items-center gap-4 min-w-0">
            <span className="font-semibold text-slate-200 truncate">
              {sessions.find(s => s.id === activeSessionId)?.title || 'No active conversation'}
            </span>
            
            {/* RAG Loaded Documents List */}
            {activeSessionId && (
              <div className="hidden md:flex items-center gap-1.5 overflow-x-auto max-w-xs py-1">
                {sessionDocuments.map((doc, idx) => (
                  <span key={idx} className="flex items-center gap-1 text-[10px] bg-slate-900 border border-slate-800 px-2.5 py-0.5 rounded-full text-slate-400 font-medium whitespace-nowrap">
                    <FileText className="w-3.5 h-3.5 text-violet-400 shrink-0" />
                    {doc}
                  </span>
                ))}
              </div>
            )}
          </div>

          <div className="flex items-center gap-4">
            {/* Document Uploader */}
            {activeSessionId && (
              <div className="flex items-center">
                <input
                  type="file"
                  id="rag-file-upload"
                  accept=".pdf,.txt,.md"
                  onChange={handleFileUpload}
                  className="hidden"
                  disabled={isUploading || isGenerating}
                />
                <label
                  htmlFor="rag-file-upload"
                  className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border font-medium cursor-pointer transition-all ${
                    isUploading 
                      ? 'bg-slate-900 border-slate-800 text-slate-500' 
                      : 'bg-slate-900 border-slate-800 hover:border-violet-500/50 text-slate-300'
                  }`}
                >
                  {isUploading ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-violet-500" />
                      <span>{uploadStatus || 'Vectorizing...'}</span>
                    </>
                  ) : (
                    <>
                      <Paperclip className="w-3.5 h-3.5 text-violet-400" />
                      <span>Attach PDF/Text</span>
                    </>
                  )}
                </label>
              </div>
            )}

            {/* Model Selection Dropdown */}
            <div className="flex items-center gap-2">
              <label className="text-xs text-slate-500 font-medium font-mono uppercase">Model:</label>
              <select
                value={selectedModel?.key ?? ''}
                onChange={(e) => setSelectedModelKey(e.target.value)}
                disabled={isGenerating || !gpu.supported}
                title="Downloaded from Hugging Face on first use, then cached by your browser"
                className="bg-slate-900 border border-slate-800 rounded-lg text-sm px-3 py-1.5 focus:outline-none focus:border-violet-500 cursor-pointer disabled:opacity-50"
              >
                {models.length === 0 ? (
                  <option>No models found</option>
                ) : (
                  models.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.label} · {formatGB(m.vramMB)} VRAM
                    </option>
                  ))
                )}
              </select>
            </div>
          </div>
        </header>

        {/* WebGPU support warning */}
        {gpu.checked && !gpu.supported && (
          <div className="flex items-start gap-3 bg-amber-950/40 border-b border-amber-900/60 px-6 py-3 text-sm text-amber-200">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0 text-amber-400" />
            <p>
              The chat model needs WebGPU, which this browser doesn't provide. Use a recent Chrome or Edge on
              desktop. Attaching documents still works here.
              {gpu.reason && <span className="block text-xs text-amber-400/70 mt-0.5">{gpu.reason}</span>}
            </p>
          </div>
        )}

        {/* Settings panel (System instructions drawer) */}
        {showSettings && (
          <div className="bg-slate-900/60 border-b border-slate-800/80 p-4 transition-all animate-fadeIn">
            <h3 className="text-sm font-semibold text-slate-300 mb-2">Custom System Prompt</h3>
            <textarea
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="e.g. You are a concise coding assistant that speaks Spanish..."
              className="w-full bg-slate-950 border border-slate-800 rounded-lg text-sm p-3 text-slate-300 focus:outline-none focus:border-violet-500"
              rows={2}
            />
          </div>
        )}

        {/* CHAT BUBBLE VIEW CONTAINER */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {!activeSessionId ? (
            // State: No active session
            <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto">
              <Bot className="w-16 h-16 text-violet-500 mb-4 animate-bounce" />
              <h2 className="text-2xl font-bold mb-2">Create a Session</h2>
              <p className="text-slate-400 text-sm">
                Click the <strong className="text-slate-200">New Chat</strong> button in the sidebar to start your
                private assistant. Everything runs in this browser tab.
              </p>
            </div>
          ) : messages.length === 0 ? (
            // State: Fresh conversation, show Quick Prompt Suggestions
            <div className="h-full flex flex-col justify-center max-w-2xl mx-auto space-y-8">
              <div className="text-center">
                <Sparkles className="w-12 h-12 text-violet-500 mx-auto mb-4" />
                <h1 className="text-3xl font-extrabold tracking-tight mb-2">What shall we build today?</h1>
                <p className="text-slate-400 text-sm">
                  Powered by {selectedModel?.label ?? 'an open model'} running 100% in your browser with WebGPU.
                </p>
                <p className="text-slate-500 text-xs mt-1">
                  The first answer downloads the model from Hugging Face; after that it loads from your browser cache.
                </p>
              </div>

              {/* Suggestion Cards */}
              <div className="grid grid-cols-2 gap-4">
                <button
                  onClick={() => handleQuickPrompt('Write a clean Python script to scrape a website and save data to SQLite.')}
                  className="text-left p-4 rounded-xl bg-slate-900/40 border border-slate-800/60 hover:bg-slate-900/90 hover:border-violet-500/50 transition-all duration-300 group"
                >
                  <h3 className="font-semibold text-slate-200 group-hover:text-violet-400 mb-1">Code SQLite Scraper</h3>
                  <p className="text-xs text-slate-400">Scrape pages in Python and output a database connection.</p>
                </button>

                <button
                  onClick={() => handleQuickPrompt('Explain quantum computing and superposition in a simple, engaging way.')}
                  className="text-left p-4 rounded-xl bg-slate-900/40 border border-slate-800/60 hover:bg-slate-900/90 hover:border-violet-500/50 transition-all duration-300 group"
                >
                  <h3 className="font-semibold text-slate-200 group-hover:text-violet-400 mb-1">Explain Quantum Physics</h3>
                  <p className="text-xs text-slate-400">Break down superposition using analogies.</p>
                </button>

                <button
                  onClick={() => handleQuickPrompt('Compare SQL and NoSQL databases. When should I choose one over the other?')}
                  className="text-left p-4 rounded-xl bg-slate-900/40 border border-slate-800/60 hover:bg-slate-900/90 hover:border-violet-500/50 transition-all duration-300 group"
                >
                  <h3 className="font-semibold text-slate-200 group-hover:text-violet-400 mb-1">SQL vs NoSQL</h3>
                  <p className="text-xs text-slate-400">A clear framework for backend database decision making.</p>
                </button>

                <button
                  onClick={() => handleQuickPrompt('Write a beautiful CSS glassmorphic panel style using vanilla code.')}
                  className="text-left p-4 rounded-xl bg-slate-900/40 border border-slate-800/60 hover:bg-slate-900/90 hover:border-violet-500/50 transition-all duration-300 group"
                >
                  <h3 className="font-semibold text-slate-200 group-hover:text-violet-400 mb-1">CSS Glassmorphism</h3>
                  <p className="text-xs text-slate-400">Quick recipe for transparent modern layouts.</p>
                </button>
              </div>
            </div>
          ) : (
            // State: Active Chat bubbles list
            <div className="max-w-3xl mx-auto space-y-6">
              {messages.map((msg, index) => (
                <div
                  key={index}
                  className={`flex gap-4 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                >
                  {/* Avatar Icon */}
                  {msg.role === 'assistant' && (
                    <div className="w-8 h-8 rounded-lg bg-violet-600/20 border border-violet-500/30 flex items-center justify-center shrink-0">
                      <Bot className="w-5 h-5 text-violet-400" />
                    </div>
                  )}

                  {/* Message Bubble Container */}
                  <div
                    className={`max-w-xl px-4 py-3 rounded-2xl text-sm leading-relaxed border shadow-sm ${
                      msg.role === 'user'
                        ? 'bg-slate-800 border-slate-700 text-slate-100 rounded-tr-none'
                        : 'bg-slate-900/80 border-slate-800/80 text-slate-200 rounded-tl-none prose prose-invert max-w-none'
                    }`}
                  >
                    {msg.role === 'user' ? (
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    ) : (
                      // Render AI output as Markdown with react-markdown
                      <ReactMarkdown
                        components={{
                          pre({ children }) {
                            return (
                              <pre className="bg-slate-950 p-3 rounded-lg overflow-x-auto border border-slate-800 font-mono text-xs my-2 text-emerald-400">
                                {children}
                              </pre>
                            );
                          },
                          code({ className, children }) {
                            // Fenced blocks carry a language class or span several lines
                            const isBlock = /language-/.test(className || '') || String(children).includes('\n');
                            return isBlock ? (
                              <code className={className}>{children}</code>
                            ) : (
                              <code className="bg-slate-950 text-pink-400 px-1 py-0.5 rounded font-mono text-xs">
                                {children}
                              </code>
                            );
                          }
                        }}
                      >
                        {msg.content || '...'}
                      </ReactMarkdown>
                    )}
                  </div>

                  {msg.role === 'user' && (
                    <div className="w-8 h-8 rounded-lg bg-slate-800 border border-slate-700 flex items-center justify-center shrink-0">
                      <User className="w-5 h-5 text-slate-400" />
                    </div>
                  )}
                </div>
              ))}
              
              {/* Thinking Indicator */}
              {isGenerating && messages[messages.length - 1]?.content === '' && (
                <div className="flex gap-4 justify-start">
                  <div className="w-8 h-8 rounded-lg bg-violet-600/20 border border-violet-500/30 flex items-center justify-center shrink-0">
                    <Bot className="w-5 h-5 text-violet-400 animate-spin" />
                  </div>
                  <div className="max-w-xl w-full px-4 py-3 rounded-2xl text-sm bg-slate-900/80 border-slate-800/80 text-slate-400 rounded-tl-none">
                    <p className="italic">{status?.text || 'LocalMind is thinking...'}</p>
                    {typeof status?.progress === 'number' && status.progress < 1 && (
                      <div className="mt-2 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-violet-500 transition-all"
                          style={{ width: `${Math.round(status.progress * 100)}%` }}
                        />
                      </div>
                    )}
                  </div>
                </div>
              )}
              
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* BOTTOM INPUT BAR */}
        <footer className="p-6 border-t border-slate-900 bg-slate-950/50 backdrop-blur max-w-3xl w-full mx-auto">
          <div className="relative flex items-center bg-slate-900 border border-slate-800 rounded-2xl focus-within:border-violet-500 transition-all p-1.5">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSendMessage();
                }
              }}
              placeholder={activeSessionId ? "Ask anything... (Enter to send, Shift+Enter for new line)" : "Please select or create a session first"}
              disabled={!activeSessionId}
              rows={1}
              className="flex-1 bg-transparent resize-none focus:outline-none pl-4 pr-12 text-sm text-slate-200 placeholder-slate-500 max-h-36 py-2"
            />

            {/* Action buttons (Send or Stop streaming) */}
            <div className="absolute right-3 flex items-center gap-2">
              {isGenerating ? (
                <button
                  type="button"
                  onClick={handleStopGeneration}
                  className="bg-red-600 hover:bg-red-500 text-white p-2 rounded-xl transition-all shadow-md active:scale-95"
                  title="Stop generation"
                >
                  <Square className="w-4 h-4 fill-white" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => handleSendMessage()}
                  disabled={!activeSessionId || !input.trim()}
                  className="bg-violet-600 hover:bg-violet-500 disabled:opacity-40 disabled:hover:bg-violet-600 text-white p-2 rounded-xl transition-all shadow-md active:scale-95 cursor-pointer"
                >
                  <Send className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>
          <div className="text-center mt-2 text-[10px] text-slate-600">
            LocalMind runs entirely in your browser. Models are downloaded once from Hugging Face; your chats and
            documents stay on this device (IndexedDB).
          </div>
        </footer>
      </main>
    </div>
  );
}
