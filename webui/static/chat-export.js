import {pageLabel} from './knowledge.js';

export function markdownFilename(title) {
  const clean = title.replace(/[\\/:*?"<>|\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]+/gu, '-');
  const stem = Array.from(clean).slice(0, 60).join('').replace(/^[.\s-]+|[.\s-]+$/gu, '');
  const reserved = /^(?:con|prn|aux|nul|(?:com|lpt)[0-9¹²³])(?:\.|$)/iu.test(stem);
  return `${stem && !reserved ? stem : 'Sterlet 对话'}.md`;
}

// Keep metadata on one line and prevent snippets from introducing Markdown links or HTML.
function plain(value) {
  return String(value ?? '').replace(/\s+/gu, ' ').trim().replace(/[\\`*\[\]<>]/gu, '\\$&');
}

function codeSpan(value) {
  const text = String(value ?? '').replace(/\s+/gu, ' ').trim();
  const longest = Math.max(0, ...(text.match(/`+/gu) || []).map(run => run.length));
  const fence = '`'.repeat(longest + 1);
  const pad = text.startsWith('`') || text.endsWith('`') ? ' ' : '';
  return `${fence}${pad}${text}${pad}${fence}`;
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

const VERIFY_ISSUE_LABELS = {
  invalid_citation_mark: '非法引用标号',
  ungrounded_kb_claim: '未检索妄断',
  entity_substitution: '实体偷换',
  numeric_mismatch: '数值无依据',
};

function deepSections(telemetry) {
  if (!telemetry || typeof telemetry !== 'object') return [];
  const sections = [];
  const plan = telemetry.research_plan;
  if (plan && (plan.summary || (Array.isArray(plan.tasks) && plan.tasks.length))) {
    const lines = [];
    if (plan.summary) lines.push(plain(plan.summary));
    for (const task of Array.isArray(plan.tasks) ? plan.tasks : []) {
      if (!task || typeof task !== 'object') continue;
      const hint = task.tool_hint ? ` (${plain(task.tool_hint)})` : '';
      const id = task.task_id ? `${codeSpan(task.task_id)} ` : '';
      lines.push(`- ${id}${plain(task.title || '子任务')}${hint}`);
    }
    if (lines.length) sections.push('#### DeepAgent 研究计划', lines.join('\n'));
  }
  const files = Array.isArray(telemetry.scratchpad_list) ? telemetry.scratchpad_list : [];
  const fileNames = files.map(item => item?.name).filter(Boolean).map(plain);
  if (fileNames.length) sections.push(`**草稿工作区** ${fileNames.join('、')}`);
  const v = telemetry.verification;
  if (v && typeof v === 'object') {
    const attempt = Number.isFinite(v.attempt) ? v.attempt : 0;
    let status = v.passed ? (attempt > 0 ? `重试纠偏 ${attempt} 次后通过` : '核验通过') : '核验未通过';
    if (v.action === 'sanitized') status = '引用标号已净化';
    const issues = Array.isArray(v.issues)
      ? v.issues.map(code => Object.hasOwn(VERIFY_ISSUE_LABELS, code) ? VERIFY_ISSUE_LABELS[code] : plain(code))
      : [];
    const detail = issues.length ? `（问题：${issues.join('、')}）` : '';
    sections.push(`**Verifier 核验** ${status}${detail}`);
  }
  return sections;
}

export function sessionMarkdown(title, messages) {
  const blocks = [`# ${plain(title)}`, `导出时间 ${new Date().toLocaleString('zh-CN')}`];
  let turn = 0;
  for (const message of messages) {
    if (message.role === 'user') {
      blocks.push(`## 第 ${++turn} 轮提问`, message.content);
    } else if (message.role === 'assistant') {
      blocks.push('### 回答', message.content || '（暂无回答）');
      blocks.push(...deepSections(message.telemetry));
      const tools = new Set(Array.from(message.tools_used ?? message.steps?.map(step => step?.tool) ?? []).filter(Boolean));
      if (tools.size) blocks.push(`**调用工具** ${Array.from(tools, plain).join('、')}`);
      const sources = references(message.citations || []);
      if (sources.length) blocks.push('#### 参考来源', sources.join('\n'));
    }
  }
  return blocks.join('\n\n') + '\n';
}
