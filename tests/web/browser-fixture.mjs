import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright-core';

export const origin = 'http://imaginer.test';
const web = new URL('../../src/imaginer/web/', import.meta.url);
const contentTypes = { html: 'text/html', js: 'text/javascript', css: 'text/css' };

/** Run the production browser UI against an isolated, simulated API. */
export async function openBrowser(t, handleRequest) {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const context = await browser.newContext();
  const errors = [];

  await context.route('**/*', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== origin) return route.abort();
    const file = url.pathname === '/' ? 'index.html' : url.pathname.startsWith('/ui/') ? url.pathname.slice(4) : null;
    if (file) {
      const body = await readFile(new URL(file, web));
      return route.fulfill({ contentType: contentTypes[file.split('.').pop()], body });
    }
    const respond = (json, status = 200) => route.fulfill({ status, json });
    return handleRequest(request, url, respond, route);
  });
  async function newPage() {
    const page = await context.newPage();
    page.setDefaultTimeout(10_000);
    page.on('pageerror', (error) => errors.push(error.message));
    return page;
  }
  return { page: await newPage(), newPage, errors };
}
