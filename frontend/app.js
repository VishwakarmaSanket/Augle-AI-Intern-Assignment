const state = {
    conversation: null,
    conversations: [],
    models: [],
    overview: null,
    view: 'workspace',
    emptyTemplate: null,
};

const $ = (selector) => document.querySelector(selector);

const ICONS = {
    checkCircle: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>',
    alertTriangle: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
    circleX: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/></svg>',
    loader: '<svg class="spin" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>',
    copy: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>',
    check: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>',
    file: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/></svg>',
    shield: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/></svg>',
    user: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
    cpu: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    code: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m18 16 4-4-4-4"/><path d="m6 8-4 4 4 4"/><path d="m14.5 4-5 16"/></svg>',
};

function escapeHtml(text) {
    return String(text ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatInline(text) {
    const codeTokens = [];
    let working = String(text ?? '').replace(/`([^`]+)`/g, (_, code) => {
        const idx = codeTokens.length;
        codeTokens.push(`<code>${escapeHtml(code)}</code>`);
        return `\u0000CODE${idx}\u0000`;
    });

    working = escapeHtml(working);
    working = working.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
        return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    working = working.replace(/\[([A-Za-z0-9_./\\-]+\.(?:md|json|py|csv|txt))\]/g, '<span class="cite-pill">$1</span>');
    working = working.replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>');
    working = working.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    working = working.replace(/(^|[^\w])__([^_]+)__(?=[^\w]|$)/g, '$1<strong>$2</strong>');
    working = working.replace(/(^|[^\w])\*([^*\n]+)\*(?=[^\w]|$)/g, '$1<em>$2</em>');
    working = working.replace(/(^|[^\w])_([^_\n]+)_(?=[^\w]|$)/g, '$1<em>$2</em>');
    working = working.replace(/~~([^~]+)~~/g, '<del>$1</del>');

    return working.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeTokens[Number(i)] || '');
}

function splitTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
    if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
    const cells = [];
    let current = '';
    let inCode = false;
    for (let i = 0; i < trimmed.length; i += 1) {
        const ch = trimmed[i];
        if (ch === '\\' && trimmed[i + 1] === '|') {
            current += '|';
            i += 1;
            continue;
        }
        if (ch === '`') inCode = !inCode;
        if (ch === '|' && !inCode) {
            cells.push(current.trim());
            current = '';
        } else {
            current += ch;
        }
    }
    cells.push(current.trim());
    return cells;
}

function parseTableAlignments(line) {
    return splitTableRow(line).map((cell) => {
        const clean = cell.trim();
        if (/^:-+:$/.test(clean)) return 'center';
        if (/^-+:$/.test(clean)) return 'right';
        return 'left';
    });
}

function isTableSeparator(line) {
    const trimmed = line.trim();
    return /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$/.test(trimmed) && trimmed.includes('-');
}

function renderMarkdownBlocks(lines) {
    const blocks = [];
    let i = 0;

    while (i < lines.length) {
        const raw = lines[i];
        const trimmed = raw.trim();

        if (!trimmed) {
            i += 1;
            continue;
        }

        const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
        if (codeMatch) {
            blocks.push(trimmed);
            i += 1;
            continue;
        }

        if (/^(?:---+|\*\*\*+|___+)$/.test(trimmed)) {
            blocks.push('<hr class="md-hr">');
            i += 1;
            continue;
        }

        const headingMatch = trimmed.match(/^(#{1,6})\s+(.+?)\s*#*$/);
        if (headingMatch) {
            const level = headingMatch[1].length;
            const title = headingMatch[2];
            if (/^(VERIFIED FACTS|MISSING INFORMATION|RECOMMENDATIONS):?$/i.test(title)) {
                blocks.push(`<h4 class="evidence-heading">${escapeHtml(title.replace(/:$/, ''))}</h4>`);
            } else {
                blocks.push(`<h${level} class="md-h md-h${level}">${formatInline(title)}</h${level}>`);
            }
            i += 1;
            continue;
        }

        if (/^(VERIFIED FACTS|MISSING INFORMATION|RECOMMENDATIONS):?$/i.test(trimmed)) {
            blocks.push(`<h4 class="evidence-heading">${escapeHtml(trimmed.replace(/:$/, ''))}</h4>`);
            i += 1;
            continue;
        }

        if (raw.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
            const headers = splitTableRow(raw);
            const aligns = parseTableAlignments(lines[i + 1]);
            i += 2;
            const bodyRows = [];
            while (i < lines.length && lines[i].trim() && lines[i].includes('|') && !/^#{1,6}\s/.test(lines[i].trim())) {
                bodyRows.push(splitTableRow(lines[i]));
                i += 1;
            }
            const thead = `<thead><tr>${headers.map((h, idx) => `<th style="text-align:${aligns[idx] || 'left'}">${formatInline(h)}</th>`).join('')}</tr></thead>`;
            const tbody = bodyRows.length
                ? `<tbody>${bodyRows.map((row) => `<tr>${headers.map((_, idx) => `<td style="text-align:${aligns[idx] || 'left'}">${formatInline(row[idx] ?? '')}</td>`).join('')}</tr>`).join('')}</tbody>`
                : '';
            blocks.push(`<div class="md-table-wrap"><table class="data-table md-table">${thead}${tbody}</table></div>`);
            continue;
        }

        if (/^\s*>\s?/.test(raw)) {
            const quoteLines = [];
            while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
                quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
                i += 1;
            }
            blocks.push(`<blockquote class="md-blockquote">${renderMarkdownBlocks(quoteLines)}</blockquote>`);
            continue;
        }

        const listMatch = raw.match(/^(\s*)([-*+]|\d+[.)])\s+(.+)$/);
        if (listMatch) {
            const stack = [];
            const rootItems = [];
            const closeTo = (indent) => {
                while (stack.length > 1 && stack[stack.length - 1].indent > indent) {
                    const finished = stack.pop();
                    const parent = stack[stack.length - 1];
                    parent.items[parent.items.length - 1] += `<${finished.tag}>${finished.items.map((item) => `<li>${item}</li>`).join('')}</${finished.tag}>`;
                }
            };
            while (i < lines.length) {
                const m = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.+)$/);
                if (!m) break;
                const indent = m[1].replace(/\t/g, '    ').length;
                const tag = /^\d/.test(m[2]) ? 'ol' : 'ul';
                const text = formatInline(m[3]);
                if (!stack.length) {
                    stack.push({ indent, tag, items: [text] });
                } else if (indent > stack[stack.length - 1].indent && stack[stack.length - 1].items.length) {
                    stack.push({ indent, tag, items: [text] });
                } else {
                    closeTo(indent);
                    const top = stack[stack.length - 1];
                    if (top.tag !== tag && stack.length === 1) {
                        rootItems.push(`<${top.tag}>${top.items.map((item) => `<li>${item}</li>`).join('')}</${top.tag}>`);
                        stack[0] = { indent, tag, items: [text] };
                    } else {
                        top.items.push(text);
                    }
                }
                i += 1;
            }
            closeTo(-1);
            if (stack.length) {
                const top = stack.pop();
                rootItems.push(`<${top.tag}>${top.items.map((item) => `<li>${item}</li>`).join('')}</${top.tag}>`);
            }
            blocks.push(rootItems.join(''));
            continue;
        }

        const paraLines = [];
        while (i < lines.length) {
            const next = lines[i];
            const nextTrim = next.trim();
            if (!nextTrim) break;
            if (/^@@CODEBLOCK_\d+@@$/.test(nextTrim)) break;
            if (/^(#{1,6})\s+/.test(nextTrim)) break;
            if (/^(?:---+|\*\*\*+|___+)$/.test(nextTrim)) break;
            if (/^\s*>\s?/.test(next)) break;
            if (/^(\s*)([-*+]|\d+[.)])\s+/.test(next)) break;
            if (/^(VERIFIED FACTS|MISSING INFORMATION|RECOMMENDATIONS):?$/i.test(nextTrim)) break;
            if (next.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) break;
            paraLines.push(nextTrim);
            i += 1;
        }
        blocks.push(`<p>${paraLines.map((line) => formatInline(line)).join('<br>')}</p>`);
    }

    return blocks.join('');
}

function formatMessageBody(content) {
    const normalized = String(content ?? '').replace(/\r\n/g, '\n');
    if (!normalized.trim()) {
        return '<p class="composer-preview-empty">Nothing to preview yet.</p>';
    }

    const codeBlocks = [];
    const lines = normalized.split('\n');
    const withoutCode = [];
    for (let i = 0; i < lines.length; i += 1) {
        const fence = lines[i].match(/^\s*(```|~~~)\s*([^\s`]*)\s*$/);
        if (!fence) {
            withoutCode.push(lines[i]);
            continue;
        }
        const marker = fence[1];
        const lang = fence[2] || 'text';
        const codeLines = [];
        i += 1;
        while (i < lines.length && !new RegExp(`^\\s*${marker}\\s*$`).test(lines[i])) {
            codeLines.push(lines[i]);
            i += 1;
        }
        const rawCode = codeLines.join('\n');
        const idx = codeBlocks.length;
        codeBlocks.push(
            `<div class="md-code-block"><div class="md-code-header"><span class="md-code-lang">${escapeHtml(lang)}</span><button type="button" class="btn btn-ghost md-copy-code">${ICONS.copy}<span>Copy</span></button></div><pre><code>${escapeHtml(rawCode)}</code></pre></div>`
        );
        withoutCode.push(`@@CODEBLOCK_${idx}@@`);
    }

    let html = renderMarkdownBlocks(withoutCode);
    html = html.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => codeBlocks[Number(idx)] || '');
    return html || `<p>${escapeHtml(normalized)}</p>`;
}

function wireCodeCopyButtons(root) {
    if (!root) return;
    root.querySelectorAll('.md-copy-code').forEach((btn) => {
        btn.onclick = async () => {
            const code = btn.closest('.md-code-block')?.querySelector('pre code')?.textContent || '';
            try {
                await navigator.clipboard.writeText(code);
                btn.innerHTML = `${ICONS.check}<span>Copied</span>`;
                setTimeout(() => {
                    btn.innerHTML = `${ICONS.copy}<span>Copy</span>`;
                }, 1500);
            } catch {
                showNotice('Clipboard access unavailable in this browser context.', 'warning');
            }
        };
    });
}

async function api(path, options = {}) {
    const response = await fetch(path, {
        headers: { 'Content-Type': 'application/json' },
        ...options,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(data.detail?.message || data.detail || 'Request failed');
    }
    return data;
}

function showNotice(message, kind = 'info') {
    const notice = $('#notice');
    if (!message) {
        notice.hidden = true;
        notice.className = 'notice';
        notice.innerHTML = '';
        return;
    }
    const icon = kind === 'success'
        ? ICONS.checkCircle
        : kind === 'warning'
            ? ICONS.alertTriangle
            : kind === 'error'
                ? ICONS.circleX
                : ICONS.loader;
    notice.hidden = false;
    notice.className = `notice ${kind}`;
    notice.innerHTML = `${icon}<span>${escapeHtml(message)}</span>`;
}

function applyTheme(theme) {
    const normalized = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', normalized);
    localStorage.setItem('projectiq_theme', normalized);
    const toggle = $('#themeToggle');
    const moon = $('#themeIconMoon');
    const sun = $('#themeIconSun');
    if (toggle) {
        toggle.setAttribute('aria-checked', String(normalized === 'dark'));
        toggle.setAttribute('aria-label', normalized === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
    }
    if (sun && moon) {
        sun.classList.toggle('active', normalized === 'light');
        moon.classList.toggle('active', normalized === 'dark');
    }
}

function initTheme() {
    const saved = localStorage.getItem('projectiq_theme');
    if (saved) {
        applyTheme(saved);
        return;
    }
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    applyTheme(prefersDark ? 'dark' : 'light');
}

function setView(view) {
    state.view = view;
    const isWorkspace = view === 'workspace';
    $('#workspaceView').hidden = !isWorkspace;
    $('#overviewView').hidden = isWorkspace;
    $('#inspector').hidden = !isWorkspace;
    $('#toggleInspector').hidden = !isWorkspace;
    $('#navWorkspace').classList.toggle('active', isWorkspace);
    $('#navOverview').classList.toggle('active', !isWorkspace);
    $('#navWorkspace').setAttribute('aria-current', isWorkspace ? 'page' : 'false');
    $('#navOverview').setAttribute('aria-current', !isWorkspace ? 'page' : 'false');
    $('#headerTitle').textContent = isWorkspace ? 'Project Assistant' : 'System Overview';
    $('#shell').classList.remove('mobile-sidebar-open');
    if (!isWorkspace && !state.overview) {
        loadOverview();
    }
}

function showEmptyState() {
    const messagesEl = $('#messages');
    messagesEl.innerHTML = '';
    if (state.emptyTemplate) {
        messagesEl.appendChild(state.emptyTemplate.cloneNode(true));
        bindSuggestionClicks();
        renderEmptySnapshot();
    }
}

function renderEmptySnapshot() {
    const container = $('#emptySnapshot');
    if (!container) return;
    if (!state.overview) {
        container.innerHTML = '';
        return;
    }
    const prov = state.overview.provenance || {};
    const ds = state.overview.dataset || {};
    const tr = state.overview.training || {};
    const ev = tr.evaluation || {};
    const verifiedBoxes = ds.class_counts
        ? Object.values(ds.class_counts).reduce((a, b) => a + Number(b || 0), 0)
        : null;
    const verifiedImages = prov.cleaning_report?.accepted_positive_images ?? null;

    const cards = [
        {
            label: 'Verified Ground Truth',
            value: verifiedImages !== null ? `${verifiedImages} imgs` : 'Pending',
            meta: verifiedBoxes !== null ? `${verifiedBoxes} GT boxes` : 'No cleaned COCO',
        },
        {
            label: 'Provenance Corpus',
            value: prov.source_records != null ? `${prov.source_records} imgs` : 'Unavailable',
            meta: prov.unique_source_groups != null ? `${prov.unique_source_groups} source groups` : 'D-019 license check',
        },
        {
            label: 'GridDetector Best',
            value: ev.ap_50 != null ? `AP50 ${Number(ev.ap_50).toFixed(3)}` : 'Not trained',
            meta: tr.best_epoch != null ? `Epoch ${tr.best_epoch}/${tr.epochs_completed}` : 'Run train.py',
        },
    ];
    container.innerHTML = cards.map((card) => `
        <div class="snapshot-card">
            <div class="snapshot-label">${escapeHtml(card.label)}</div>
            <div class="snapshot-value">${escapeHtml(card.value)}</div>
            <div class="snapshot-meta">${escapeHtml(card.meta)}</div>
        </div>
    `).join('');
}

function statusMeta(status) {
    if (status === 'provider_unavailable') {
        return { label: 'Provider unavailable', icon: ICONS.alertTriangle };
    }
    if (status === 'failed') {
        return { label: 'Failed', icon: ICONS.circleX };
    }
    return { label: 'Complete', icon: ICONS.checkCircle };
}

function updateInspectorFromMessages(messages) {
    const assistantMessages = (messages || []).filter((m) => m.role === 'assistant');
    const latest = assistantMessages[assistantMessages.length - 1];

    const sourcesEl = $('#inspectorSources');
    if (latest && latest.sources?.length) {
        sourcesEl.innerHTML = latest.sources.map((src) => `
            <div class="inspector-item">
                <div class="inspector-item-path">${escapeHtml(src.path)}</div>
                <div class="inspector-item-meta">${escapeHtml(src.type || 'evidence')} · ${escapeHtml(src.section || 'chunk')}</div>
            </div>
        `).join('');
    } else {
        sourcesEl.innerHTML = '<p class="inspector-empty">Send a question or select an assistant response to inspect cited chunks and tool runs.</p>';
    }

    const allActivity = assistantMessages.flatMap((m) => m.activity || []);
    const activityEl = $('#inspectorActivity');
    if (allActivity.length) {
        activityEl.innerHTML = allActivity.map((act) => `
            <div class="inspector-item">
                <div class="inspector-item-path">${escapeHtml(act.tool)}</div>
                <div class="inspector-item-meta">Status: ${escapeHtml(act.status || 'complete')}</div>
            </div>
        `).join('');
    } else {
        activityEl.innerHTML = '<p class="inspector-empty">No tool calls recorded in the active thread.</p>';
    }
}

function renderMessage(message) {
    const emptyEl = $('#emptyState');
    if (emptyEl) emptyEl.remove();

    const isUser = message.role === 'user';
    const originalMarkdown = String(message.content || '');
    let currentMarkdown = originalMarkdown;
    const article = document.createElement('article');
    article.className = `message ${message.role} ${message.status || ''}`.trim();

    const meta = statusMeta(message.status);
    const statusBadge = !isUser
        ? `<span class="state-tag ${escapeHtml(message.status || 'complete')}">${meta.icon}<span>${escapeHtml(meta.label)}</span></span>`
        : '';

    const mdEditButtonHtml = !isUser
        ? `<button type="button" class="btn btn-ghost md-toggle-btn" aria-expanded="false" aria-label="Edit Markdown">${ICONS.code}<span>Markdown</span></button>`
        : '';

    const copyButtonHtml = !isUser
        ? `<button type="button" class="btn btn-ghost copy-btn" aria-label="Copy response">${ICONS.copy}<span>Copy</span></button>`
        : '';

    const activityHtml = !isUser && message.activity?.length
        ? `<div class="activity-strip">${message.activity.map((item) => `<span class="tool-pill">${ICONS.shield}<span>${escapeHtml(item.tool)} (${escapeHtml(item.status || 'complete')})</span></span>`).join('')}</div>`
        : '';

    const sourcesHtml = message.sources?.length
        ? `<footer class="message-footer">
                <span class="sources-label">Sources:</span>
                <span>${message.sources.map((s) => `${escapeHtml(s.path)} (${escapeHtml(s.section)})`).join(' · ')}</span>
                <div class="sources-chips">${message.sources.map((s) => `<span class="source-chip">${ICONS.file}<span>${escapeHtml(s.path)}</span></span>`).join('')}</div>
           </footer>`
        : '';

    const recoveryHtml = !isUser && message.status === 'provider_unavailable'
        ? `<div class="message-recovery">
                <span>Configure a Groq API key in settings to synthesize natural-language explanations over these retrieved sources.</span>
                <button type="button" class="btn btn-secondary btn-sm open-settings-btn">Open Groq settings</button>
           </div>`
        : '';

    const editorHtml = !isUser
        ? `<div class="md-editor-panel" hidden>
                <div class="md-editor-toolbar">
                    <span class="md-editor-title">Markdown Editor (Live Preview)</span>
                    <div class="md-editor-actions">
                        <button type="button" class="btn btn-ghost md-reset-btn">Reset</button>
                        <button type="button" class="btn btn-ghost md-close-btn">Done</button>
                    </div>
                </div>
                <textarea class="md-editor-input" aria-label="Response Markdown source"></textarea>
           </div>`
        : '';

    article.innerHTML = `
        <div class="message-header">
            <span class="message-role">${isUser ? ICONS.user : ICONS.cpu}<span>${isUser ? 'You' : 'ProjectIQ Assistant'}</span></span>
            <div class="message-badges">${statusBadge}${mdEditButtonHtml}${copyButtonHtml}</div>
        </div>
        <div class="message-body">${formatMessageBody(currentMarkdown)}</div>
        ${editorHtml}
        ${activityHtml}
        ${recoveryHtml}
        ${sourcesHtml}
    `;

    const bodyEl = article.querySelector('.message-body');
    wireCodeCopyButtons(bodyEl);

    const mdToggleBtn = article.querySelector('.md-toggle-btn');
    const editorPanel = article.querySelector('.md-editor-panel');
    const editorInput = article.querySelector('.md-editor-input');
    const resetBtn = article.querySelector('.md-reset-btn');
    const closeBtn = article.querySelector('.md-close-btn');
    if (mdToggleBtn && editorPanel && editorInput) {
        editorInput.value = currentMarkdown;
        const setEditorOpen = (open) => {
            editorPanel.hidden = !open;
            mdToggleBtn.classList.toggle('active', open);
            mdToggleBtn.setAttribute('aria-expanded', String(open));
            if (open) editorInput.focus();
        };
        mdToggleBtn.onclick = () => setEditorOpen(editorPanel.hidden);
        closeBtn.onclick = () => setEditorOpen(false);
        editorInput.addEventListener('input', () => {
            currentMarkdown = editorInput.value;
            bodyEl.innerHTML = formatMessageBody(currentMarkdown);
            wireCodeCopyButtons(bodyEl);
        });
        resetBtn.onclick = () => {
            currentMarkdown = originalMarkdown;
            editorInput.value = originalMarkdown;
            bodyEl.innerHTML = formatMessageBody(originalMarkdown);
            wireCodeCopyButtons(bodyEl);
        };
    }

    const copyBtn = article.querySelector('.copy-btn');
    if (copyBtn) {
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(currentMarkdown);
                copyBtn.innerHTML = `${ICONS.check}<span>Copied</span>`;
                setTimeout(() => {
                    copyBtn.innerHTML = `${ICONS.copy}<span>Copy</span>`;
                }, 1500);
            } catch {
                showNotice('Clipboard access unavailable in this browser context.', 'warning');
            }
        };
    }

    const openSettingsBtn = article.querySelector('.open-settings-btn');
    if (openSettingsBtn) {
        openSettingsBtn.onclick = () => {
            const details = $('#settingsPanel');
            details.open = true;
            $('#shell').classList.add('mobile-sidebar-open');
            $('#apiKey').focus();
        };
    }

    const messagesEl = $('#messages');
    messagesEl.append(article);
    messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderConversations() {
    const container = $('#conversations');
    container.innerHTML = '';
    $('#conversationCount').textContent = String(state.conversations.length);

    state.conversations.forEach((c) => {
        const button = document.createElement('button');
        button.type = 'button';
        const isActive = state.conversation && state.conversation.id === c.id;
        button.className = `conversation${isActive ? ' active' : ''}`;
        const dateLabel = c.updated_at ? new Date(c.updated_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
        button.innerHTML = `<span class="conversation-title">${escapeHtml(c.title)}</span><span class="conversation-meta">${escapeHtml(dateLabel)}</span>`;
        button.onclick = () => {
            setView('workspace');
            openConversation(c.id);
            $('#shell').classList.remove('mobile-sidebar-open');
        };
        container.append(button);
    });
}

async function loadConversations() {
    state.conversations = await api('/api/conversations');
    renderConversations();
}

async function createConversation() {
    state.conversation = await api('/api/conversations', { method: 'POST' });
    showEmptyState();
    updateInspectorFromMessages([]);
    await loadConversations();
}

async function openConversation(id) {
    state.conversation = await api(`/api/conversations/${id}`);
    const messagesEl = $('#messages');
    messagesEl.innerHTML = '';
    if (!state.conversation.messages.length) {
        showEmptyState();
    } else {
        state.conversation.messages.forEach(renderMessage);
    }
    updateInspectorFromMessages(state.conversation.messages);
    renderConversations();
}

async function loadSettings() {
    try {
        const settings = await api('/api/settings/groq');
        const badge = $('#providerStatusBadge');
        if (settings.configured) {
            $('#providerState').textContent = `Configured (${settings.key_masked}; ${settings.source})`;
            badge.className = 'status-pill status-success';
        } else {
            $('#providerState').textContent = 'Groq is not configured. Evidence search remains available.';
            badge.className = 'status-pill status-warning';
            $('#model').innerHTML = '<option value="openai/gpt-oss-120b">openai/gpt-oss-120b</option>';
            return;
        }

        const result = await api('/api/models');
        state.models = result.models || [];
        if (!state.models.length) {
            $('#model').innerHTML = '<option value="openai/gpt-oss-120b">openai/gpt-oss-120b</option>';
            return;
        }
        const previous = $('#model').value;
        $('#model').innerHTML = state.models
            .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}</option>`)
            .join('');
        if (previous && state.models.some((m) => m.id === previous)) {
            $('#model').value = previous;
        } else if (state.models.some((m) => m.id === 'openai/gpt-oss-120b')) {
            $('#model').value = 'openai/gpt-oss-120b';
        }
    } catch (error) {
        showNotice(error.message, 'error');
    }
}

function renderOverview() {
    const data = state.overview;
    if (!data) return;

    const indexEl = $('#inspectorIndex');
    if (data.index?.sources?.length) {
        indexEl.innerHTML = data.index.sources.map((path) => `
            <div class="inspector-item">
                <div class="inspector-item-path">${escapeHtml(path)}</div>
                <div class="inspector-item-meta">Indexed source</div>
            </div>
        `).join('');
    } else {
        indexEl.innerHTML = '<p class="inspector-empty">No sources indexed yet.</p>';
    }

    const ds = data.dataset || {};
    const sb = data.small_boxes || {};
    const prov = data.provenance || {};
    const cr = prov.cleaning_report || {};
    const tr = data.training || {};
    const ev = tr.evaluation || {};

    const totalBoxes = ds.class_counts
        ? Object.values(ds.class_counts).reduce((a, b) => a + Number(b || 0), 0)
        : 0;

    const licenseRows = prov.licenses
        ? Object.entries(prov.licenses)
            .sort((a, b) => b[1] - a[1])
            .map(([name, count]) => `<tr><td>${escapeHtml(name)}</td><td class="mono">${escapeHtml(count)}</td></tr>`)
            .join('')
        : '<tr><td colspan="2">No license metadata</td></tr>';

    $('#overviewContent').innerHTML = `
        <article class="overview-card">
            <div class="card-title-row">
                <h4 class="card-title">Verified COCO Ground Truth</h4>
                <span class="mono-pill">${ds.available ? 'Verified' : 'Unavailable'}</span>
            </div>
            <div class="metric-row">
                <div>
                    <div class="metric-item-label">Verified Images</div>
                    <div class="metric-item-val">${escapeHtml(cr.accepted_positive_images ?? '—')}</div>
                    <div class="metric-item-sub">Negatives: ${escapeHtml(cr.accepted_negative_images ?? 0)}</div>
                </div>
                <div>
                    <div class="metric-item-label">GT Bounding Boxes</div>
                    <div class="metric-item-val">${escapeHtml(totalBoxes || '—')}</div>
                    <div class="metric-item-sub">${escapeHtml(ds.mean_boxes_per_image ?? '—')} boxes/img</div>
                </div>
                <div>
                    <div class="metric-item-label">Small Boxes (&lt;0.2%)</div>
                    <div class="metric-item-val">${escapeHtml(sb.flagged_count ?? '—')}</div>
                    <div class="metric-item-sub">Failures: ${escapeHtml(cr.validation_errors ?? 0)}</div>
                </div>
            </div>
        </article>

        <article class="overview-card">
            <div class="card-title-row">
                <h4 class="card-title">GridDetector Evaluation</h4>
                <span class="mono-pill">${tr.available ? `Epoch ${tr.best_epoch}/${tr.epochs_completed}` : 'Unavailable'}</span>
            </div>
            <div class="metric-row">
                <div>
                    <div class="metric-item-label">Test AP@0.50</div>
                    <div class="metric-item-val">${ev.ap_50 != null ? Number(ev.ap_50).toFixed(4) : '—'}</div>
                    <div class="metric-item-sub">mAP@[.50:.95]: ${ev.map_50_95 != null ? Number(ev.map_50_95).toFixed(4) : '—'}</div>
                </div>
                <div>
                    <div class="metric-item-label">Best Val Loss</div>
                    <div class="metric-item-val">${tr.best_val_loss != null ? Number(tr.best_val_loss).toFixed(3) : '—'}</div>
                    <div class="metric-item-sub">Matched IoU: ${ev.mean_matched_iou != null ? Number(ev.mean_matched_iou).toFixed(3) : '—'}</div>
                </div>
                <div>
                    <div class="metric-item-label">Split (Tr / Va / Te)</div>
                    <div class="metric-item-val">${escapeHtml(ev.train_images ?? '—')}/${escapeHtml(ev.validation_images ?? '—')}/${escapeHtml(ev.test_images ?? '—')}</div>
                    <div class="metric-item-sub">Groups: ${escapeHtml(ev.unique_groups ?? '—')}</div>
                </div>
            </div>
        </article>

        <article class="overview-card">
            <div class="card-title-row">
                <h4 class="card-title">Provenance &amp; License Distribution</h4>
                <span class="mono-pill">${escapeHtml(prov.source_records ?? 0)} records</span>
            </div>
            <table class="data-table">
                <thead>
                    <tr><th>License (D-019)</th><th>Images</th></tr>
                </thead>
                <tbody>${licenseRows}</tbody>
            </table>
        </article>

        <article class="overview-card">
            <div class="card-title-row">
                <h4 class="card-title">Indexed Knowledge Base</h4>
                <span class="mono-pill">${escapeHtml(data.index?.chunk_count ?? 0)} chunks</span>
            </div>
            <table class="data-table">
                <thead>
                    <tr><th>Evidence Source Path</th></tr>
                </thead>
                <tbody>
                    ${(data.index?.sources || []).map((s) => `<tr><td class="mono">${escapeHtml(s)}</td></tr>`).join('') || '<tr><td>No sources indexed</td></tr>'}
                </tbody>
            </table>
        </article>
    `;
    renderEmptySnapshot();
}

async function loadOverview() {
    try {
        state.overview = await api('/api/overview');
        renderOverview();
    } catch {
        // Overview endpoint is optional in isolated backend unit-test mocks.
    }
}

function bindSuggestionClicks() {
    const suggestionsEl = $('#suggestions');
    if (!suggestionsEl) return;
    suggestionsEl.onclick = (event) => {
        const btn = event.target.closest('button');
        if (!btn) return;
        $('#question').value = btn.textContent.trim();
        autoResizeTextarea();
        $('#question').focus();
    };
}

function autoResizeTextarea() {
    const el = $('#question');
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
}

// Event bindings
$('#newConversation').onclick = () => {
    setView('workspace');
    createConversation();
    $('#shell').classList.remove('mobile-sidebar-open');
};

$('#navWorkspace').onclick = () => setView('workspace');
$('#navOverview').onclick = () => setView('overview');
$('#refreshOverview').onclick = () => loadOverview();

$('#themeToggle').onclick = () => {
    const current = document.documentElement.getAttribute('data-theme');
    applyTheme(current === 'dark' ? 'light' : 'dark');
};

$('#collapseSidebar').onclick = () => {
    $('#shell').classList.toggle('sidebar-collapsed');
};

$('#mobileMenuBtn').onclick = () => {
    $('#shell').classList.toggle('mobile-sidebar-open');
};

$('#sidebarBackdrop').onclick = () => {
    $('#shell').classList.remove('mobile-sidebar-open');
};

$('#toggleInspector').onclick = () => {
    const inspector = $('#inspector');
    const collapsed = inspector.classList.toggle('collapsed');
    $('#toggleInspector').setAttribute('aria-expanded', String(!collapsed));
};

$('#closeInspector').onclick = () => {
    $('#inspector').classList.add('collapsed');
    $('#toggleInspector').setAttribute('aria-expanded', 'false');
};

$('#keyForm').onsubmit = async (event) => {
    event.preventDefault();
    try {
        const result = await api('/api/settings/groq', {
            method: 'PUT',
            body: JSON.stringify({ api_key: $('#apiKey').value }),
        });
        $('#apiKey').value = '';
        showNotice(`Credential saved and tested. ${result.models.length} models discovered.`, 'success');
        await loadSettings();
    } catch (error) {
        showNotice(error.message, 'error');
    }
};

$('#removeKey').onclick = async () => {
    try {
        await api('/api/settings/groq', { method: 'DELETE' });
        showNotice('Stored credential removed.', 'success');
        await loadSettings();
    } catch (error) {
        showNotice(error.message, 'error');
    }
};

function setComposerMode(mode) {
    const isPreview = mode === 'preview';
    const textarea = $('#question');
    const preview = $('#composerPreview');
    const writeTab = $('#composerTabWrite');
    const previewTab = $('#composerTabPreview');
    if (!textarea || !preview || !writeTab || !previewTab) return;
    textarea.hidden = isPreview;
    preview.hidden = !isPreview;
    writeTab.classList.toggle('active', !isPreview);
    previewTab.classList.toggle('active', isPreview);
    writeTab.setAttribute('aria-selected', String(!isPreview));
    previewTab.setAttribute('aria-selected', String(isPreview));
    if (isPreview) {
        preview.innerHTML = formatMessageBody(textarea.value);
        wireCodeCopyButtons(preview);
    } else {
        textarea.focus();
    }
}

$('#composerTabWrite').onclick = () => setComposerMode('write');
$('#composerTabPreview').onclick = () => setComposerMode('preview');

$('#question').addEventListener('input', autoResizeTextarea);
$('#question').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        $('#chatForm').requestSubmit();
    }
});

document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
        $('#shell').classList.remove('mobile-sidebar-open');
    }
});

$('#chatForm').onsubmit = async (event) => {
    event.preventDefault();
    if (!state.conversation) await createConversation();
    const content = $('#question').value.trim();
    if (!content) return;

    setComposerMode('write');
    renderMessage({ role: 'user', content });
    $('#question').value = '';
    autoResizeTextarea();
    $('#send').disabled = true;
    showNotice('Retrieving current project evidence…', 'info');

    try {
        const message = await api(`/api/conversations/${state.conversation.id}/messages`, {
            method: 'POST',
            body: JSON.stringify({ content, model: $('#model').value || 'openai/gpt-oss-120b' }),
        });
        renderMessage(message);
        if (state.conversation.messages) {
            state.conversation.messages.push({ role: 'user', content }, message);
        }
        updateInspectorFromMessages(state.conversation.messages || [message]);

        if (message.status === 'provider_unavailable') {
            showNotice('Groq is unavailable; sources were saved with this conversation.', 'warning');
        } else if (message.status === 'failed') {
            showNotice('Assistant request failed; see details in thread.', 'error');
        } else {
            showNotice('');
        }
        await loadConversations();
    } catch (error) {
        showNotice(error.message, 'error');
    } finally {
        $('#send').disabled = false;
    }
};

// Bootstrap
initTheme();
state.emptyTemplate = $('#emptyState')?.cloneNode(true) || null;
bindSuggestionClicks();
if (window.innerWidth <= 1120) {
    $('#inspector').classList.add('collapsed');
    $('#toggleInspector').setAttribute('aria-expanded', 'false');
}

Promise.all([loadConversations(), loadSettings(), loadOverview()])
    .then(() => createConversation())
    .catch((error) => showNotice(error.message, 'error'));
