import assert from 'node:assert/strict';
import test from 'node:test';
import {markdownFilename, sessionMarkdown} from '../webui/static/chat-export.js';

test('Markdown keeps tool names and per-answer reference numbers without exposing traces or tool input', () => {
  const citation = {index: 1, source: '论文.pdf', page: 3, snippet: '实验摘要'};
  const result = sessionMarkdown('资料对照', [
    {role: 'user', content: '查看原文'},
    {
      role: 'assistant', content: '**实验结果** [1] [2] [3]',
      steps: [{tool: 'knowledge_search', input: 'private'}, {tool: 'knowledge_search', preview: 'private'}],
      telemetry: {trace_id: 'private'},
      citations: [citation, citation, {...citation, index: 2}, {index: 3, source: '收入.xlsx', sheet: '一季度', page: 1}],
    },
    {role: 'user', content: '还有网页吗？'},
    {
      role: 'assistant', content: '有 [1]', tools_used: new Set(['web_search']),
      citations: [{index: 1, source: 'https://example.org', snippet: '网页摘要'}],
    },
  ]);
  for (const text of [
    '# 资料对照', '导出时间', '查看原文', '**实验结果** [1] [2] [3]', 'knowledge_search',
    '[1] [2] 论文.pdf · 第 3 页', '[3] 收入.xlsx · 工作表 1 · 一季度', '第 2 轮提问', '还有网页吗？',
    'web_search', '[1] https://example.org — 网页摘要',
  ]) assert.ok(result.includes(text), text);
  for (const text of ['knowledge_search', '论文.pdf', '实验摘要']) assert.equal(result.split(text).length, 2);
  assert.ok(!result.includes('private'));
});

test('untrusted metadata stays on one line without introducing links or HTML', () => {
  const result = sessionMarkdown('标题\n<script>', [
    {role: 'assistant', citations: [{index: 1, source: '文件.md', snippet: '换行\n![图](https://example.org)'}]},
  ]);
  assert.ok(result.includes('标题 \\<script\\>'));
  assert.ok(result.includes('换行 !\\[图\\](https://example.org)'));
});

test('download names are short, path-safe and compatible with Windows', () => {
  assert.equal(markdownFilename('../考试:通知?*'), '考试-通知.md');
  for (const name of ['  ', '..', 'nul', 'CON.txt', 'COM1', 'lpt²']) assert.equal(markdownFilename(name), 'Sterlet 对话.md');
  assert.equal(markdownFilename('📝'.repeat(100)), '📝'.repeat(60) + '.md');
});
