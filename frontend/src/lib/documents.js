import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

/** Extracts plain text from a PDF, .txt or .md file, entirely in the browser. */
export async function extractText(file) {
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    return file.text();
  }

  // pdf.js is only loaded the first time someone attaches a PDF.
  const pdfjs = await import('pdfjs-dist');
  pdfjs.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

  const loadingTask = pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) });
  const pdf = await loadingTask.promise;
  try {
    const pages = [];
    for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber++) {
      const page = await pdf.getPage(pageNumber);
      const content = await page.getTextContent();
      pages.push(
        content.items
          .map((item) => ('str' in item ? item.str + (item.hasEOL ? '\n' : ' ') : ''))
          .join(''),
      );
    }
    return pages.join('\n');
  } finally {
    // In pdf.js 6 the loading task owns the worker transport and releases it.
    await loadingTask.destroy();
  }
}
