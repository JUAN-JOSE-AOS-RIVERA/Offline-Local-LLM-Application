import Dexie from 'dexie';

// IndexedDB replaces the backend's SQLite file. Data lives only in this browser.
export const db = new Dexie('localmind');

db.version(1).stores({
  sessions: '++id, createdAt',
  messages: '++id, sessionId',
  chunks: '++id, sessionId, [sessionId+embeddingModel]',
});

export function listSessions() {
  return db.sessions.orderBy('createdAt').reverse().toArray();
}

export async function createSession(title) {
  const session = { title, createdAt: Date.now() };
  const id = await db.sessions.add(session);
  return { id, ...session };
}

export function deleteSession(sessionId) {
  return db.transaction('rw', db.sessions, db.messages, db.chunks, async () => {
    await db.messages.where('sessionId').equals(sessionId).delete();
    await db.chunks.where('sessionId').equals(sessionId).delete();
    await db.sessions.delete(sessionId);
  });
}

export async function listMessages(sessionId) {
  const rows = await db.messages.where('sessionId').equals(sessionId).sortBy('id');
  return rows.map(({ role, content }) => ({ role, content }));
}

export function addMessage(sessionId, role, content) {
  return db.messages.add({ sessionId, role, content, createdAt: Date.now() });
}

export function addChunks(sessionId, filename, embeddingModel, items) {
  return db.chunks.bulkAdd(
    items.map(({ content, embedding }) => ({ sessionId, filename, embeddingModel, content, embedding })),
  );
}

export function getChunks(sessionId, embeddingModel) {
  return db.chunks.where('[sessionId+embeddingModel]').equals([sessionId, embeddingModel]).toArray();
}

export async function listDocuments(sessionId) {
  const names = new Set();
  await db.chunks.where('sessionId').equals(sessionId).each((chunk) => names.add(chunk.filename));
  return [...names];
}
