import {pageLabel} from './knowledge.js';

export function markdownFilename(title) {
  const clean = title.replace(/[\\/:*?"<>|\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]+/gu, '-');
  const stem = Array.from(clean).slice(0, 60).join('').replace(/^[.\s-]+|[.\s-]+$/gu, '');
  const reserved = /^(?:con|prn|aux|nul|(?:com|lpt)[0-9¹²³])(?:\.|$)/iu.test(stem);
  return `${stem && !reserved ? stem : 'Sterlet 对话'}.md`;
}

// Keep metadata on one line and prevent snippets from introducing Markdown links or HTML.
function plain(value) {
  return value.replace(/\s+/gu, ' ').trim().replace(/[\\`*\[\]<>]/gu, '\\$&');
}

function references(citations) {
  // Numbering restarts for each answer. Multiple slices can point at the same page.
  const seen = new Set();
  const sources = new Map();
  for (const cite of citations) {
    const index = Number(cite.index);
    if (!Number.isSafeInteger(index) || index < 1 || seen.has(index)) continue;
    seen.add(index);
    const label = [cite.source || '来源', pageLabel(cite), cite.kb_name].filter(Boolean).map(plain).join(' · ');
    if (!sources.has(label)) sources.set(label, {indices: [], snippets: new Set()});
    const source = sources.get(label);
    source.indices.push(`[${index}]`);
    if (cite.snippet) source.snippets.add(plain(cite.snippet));
  }
  return Array.from(sources, ([label, {indices, snippets}]) => {
    const summary = snippets.size ? ` — ${[...snippets].join(' / ')}` : '';
    return `- ${indices.join(' ')} ${label}${summary}`;
  });
}

export function sessionMarkdown(title, messages) {
  const blocks = [`# ${plain(title)}`, `导出时间 ${new Date().toLocaleString('zh-CN')}`];
  let turn = 0;
  for (const message of messages) {
    if (message.role === 'user') {
      blocks.push(`## 第 ${++turn} 轮提问`, message.content);
    } else if (message.role === 'assistant') {
      blocks.push('### 回答', message.content || '（暂无回答）');
      const tools = new Set(message.tools_used ?? message.steps?.map(step => step.tool));
      if (tools.size) blocks.push(`**调用工具** ${Array.from(tools, plain).join('、')}`);
      const sources = references(message.citations || []);
      if (sources.length) blocks.push('#### 参考来源', sources.join('\n'));
    }
  }
  return blocks.join('\n\n') + '\n';
}
