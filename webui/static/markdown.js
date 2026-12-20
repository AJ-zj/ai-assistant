// Render Markdown as DOM nodes. User/model strings only become text nodes or validated links.
export function safeLink(value) {
  if (typeof value !== 'string' || /[\s\u0000-\u001f\u007f]/u.test(value)) return null;
  if (!/^https?:\/\//i.test(value) && !/^\/(?![\/\\])/u.test(value)) return null;
  try {
    const url = new URL(value, document.baseURI);
    return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url : null;
  } catch {
    return null;
  }
}

const inlinePattern = /\\([\\`*_\[\]])|(`+)(.+?)\2|\[([^\]\n]+)\]\(([^\s\n)]+)\)|\[(\d+)\]|(\*\*\*|___|\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\7/gu;

function element(tag, content) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  return node;
}

function renderInline(parent, text, options, depth = 0) {
  if (depth >= 8) {
    parent.append(text);
    return;
  }
  let cursor = 0;
  for (const match of text.matchAll(inlinePattern)) {
    const [source, escaped, codeMark, code, label, href, citation, mark, marked] = match;
    parent.append(text.slice(cursor, match.index));
    cursor = match.index + source.length;
    if (escaped) {
      parent.append(escaped);
    } else if (codeMark) {
      parent.append(element('code', code));
    } else if (href) {
      const url = safeLink(href);
      if (!url) {
        parent.append(label);
        continue;
      }
      const anchor = element('a', label);
      anchor.href = url.href;
      anchor.target = '_blank';
      anchor.rel = 'noopener noreferrer';
      parent.append(anchor);
    } else if (citation && options.onCitation) {
      const button = element('button', `[${citation}]`);
      button.type = 'button';
      button.className = 'inline-citation';
      button.setAttribute('aria-label', `查看参考来源 ${citation}`);
      button.addEventListener('click', () => options.onCitation(Number(citation)));
      parent.append(button);
    } else if (mark) {
      const emphasis = element(mark.length > 1 ? 'strong' : 'em');
      const inner = mark.length === 3 ? element('em') : emphasis;
      renderInline(inner, marked, options, depth + 1);
      if (inner !== emphasis) emphasis.append(inner);
      parent.append(emphasis);
    } else {
      parent.append(source);
    }
  }
  parent.append(text.slice(cursor));
}

const headingPattern = /^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$/u;
const fencePattern = /^ {0,3}(`{3,}|~{3,})\s*([\w+.-]*)(?:(?<=`{3,}\s*[\w+.-]*)[^`\n]*|[^\n]*)$/u;
const listPattern = /^(\s*)([-+*]|\d+[.)])\s+(.+)$/u;
const quotePattern = /^ {0,3}>\s?/u;
const rulePattern = /^ {0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/u;

function tableCells(line) {
  return line.trim().replace(/^\||(?<!\\)\|$/gu, '').split(/(?<!\\)\|/u)
    .map(value => value.trim().replaceAll('\\|', '|'));
}

function tableDivider(line) {
  return line?.includes('|') && tableCells(line).every(cell => /^:?-{3,}:?$/u.test(cell));
}

function renderTable(lines, start, options) {
  const header = tableCells(lines[start]);
  const alignment = tableCells(lines[start + 1]).map(mark => {
    if (mark.startsWith(':') && mark.endsWith(':')) return 'center';
    return mark.endsWith(':') ? 'right' : 'left';
  });
  const container = element('div');
  container.className = 'markdown-table';
  const table = element('table');
  const head = element('thead');
  const body = element('tbody');
  function row(values, tag) {
    const node = element('tr');
    header.forEach((_, index) => {
      const cell = element(tag);
      if (tag === 'th') cell.scope = 'col';
      cell.dataset.align = alignment[index] || 'left';
      renderInline(cell, values[index] || '', options);
      node.append(cell);
    });
    return node;
  }
  head.append(row(header, 'th'));
  let next = start + 2;
  while (lines[next]?.includes('|') && lines[next].trim() && !fencePattern.test(lines[next])) {
    body.append(row(tableCells(lines[next]), 'td'));
    next += 1;
  }
  table.append(head, body);
  container.append(table);
  return {node: container, next};
}

function renderCode(value, language, options) {
  const container = element('div');
  container.className = 'markdown-code';
  const header = element('div');
  header.className = 'code-header';
  header.append(element('span', language || 'text'));
  if (options.onCopy) {
    const copy = element('button', '复制代码');
    copy.type = 'button';
    copy.className = 'code-copy';
    copy.addEventListener('click', () => options.onCopy(value));
    header.append(copy);
  }
  const pre = element('pre');
  pre.append(element('code', value));
  container.append(header, pre);
  return container;
}

function renderList(lines, start, options, depth) {
  const first = lines[start].match(listPattern);
  const indent = first[1].length;
  const ordered = /^\d/u.test(first[2]);
  const node = element(ordered ? 'ol' : 'ul');
  if (ordered) node.start = Number.parseInt(first[2], 10);
  let next = start;
  while (next < lines.length) {
    const match = lines[next].match(listPattern);
    if (!match || match[1].length !== indent || /^\d/u.test(match[2]) !== ordered) break;
    const item = element('li');
    renderInline(item, match[3], options);
    next += 1;
    if (depth < 8) {
      const nested = [];
      while (next < lines.length && /^\s+/u.test(lines[next]) && lines[next].trim()) {
        const spaces = lines[next].match(/^\s*/u)[0].length;
        if (spaces <= indent) break;
        nested.push(lines[next].slice(indent + 1));
        next += 1;
      }
      if (nested.length) renderBlocks(item, nested, options, depth + 1);
    }
    node.append(item);
  }
  return {node, next};
}

function startBlock(lines, index) {
  const line = lines[index];
  return !line?.trim() || headingPattern.test(line) || fencePattern.test(line) ||
    listPattern.test(line) || quotePattern.test(line) || rulePattern.test(line) ||
    (line.includes('|') && tableDivider(lines[index + 1]));
}

function renderBlocks(parent, lines, options, depth) {
  let index = 0;
  while (index < lines.length) {
    const line = lines[index++];
    if (!line.trim()) continue;
    const fence = line.match(fencePattern);
    const heading = line.match(headingPattern);
    if (fence) {
      const close = new RegExp(`^ {0,3}${fence[1][0]}{${fence[1].length},}\\s*$`, 'u');
      const code = [];
      while (index < lines.length && !close.test(lines[index])) code.push(lines[index++]);
      if (index < lines.length) index += 1;
      parent.append(renderCode(code.join('\n'), fence[2], options));
    } else if (heading) {
      const node = element(`h${heading[1].length}`);
      renderInline(node, heading[2], options);
      parent.append(node);
    } else if (rulePattern.test(line)) {
      parent.append(element('hr'));
    } else if (line.includes('|') && tableDivider(lines[index])) {
      const table = renderTable(lines, index - 1, options);
      index = table.next;
      parent.append(table.node);
    } else if (quotePattern.test(line) && depth < 8) {
      const quote = element('blockquote');
      const quoted = [line.replace(quotePattern, '')];
      while (index < lines.length && quotePattern.test(lines[index])) {
        quoted.push(lines[index++].replace(quotePattern, ''));
      }
      renderBlocks(quote, quoted, options, depth + 1);
      parent.append(quote);
    } else if (listPattern.test(line)) {
      const list = renderList(lines, index - 1, options, depth);
      index = list.next;
      parent.append(list.node);
    } else {
      const paragraph = element('p');
      renderInline(paragraph, line, options);
      while (index < lines.length && !startBlock(lines, index)) {
        paragraph.append(element('br'));
        renderInline(paragraph, lines[index++], options);
      }
      parent.append(paragraph);
    }
  }
}

export function renderMarkdown(markdown, options = {}) {
  const fragment = document.createDocumentFragment();
  renderBlocks(fragment, String(markdown ?? '').replace(/\r\n?/gu, '\n').split('\n'), options, 0);
  return fragment;
}
