/**
 * Main application state, session management, progressive UI, and modal workflows.
 */
(function initAppModule() {
  const { PRESETS, checkBackendHealth, askQuestion, trainText, trainFiles, clearTrainedData } =
    window.DisckyEngine;

  const state = {
    topicTitle: localStorage.getItem('discky_topic_title') || PRESETS.discky.title,
    topicContent: localStorage.getItem('discky_topic_content') || PRESETS.discky.content,
    refusalMessage: localStorage.getItem('discky_refusal_msg') || PRESETS.discky.refusal,
    engineMode: localStorage.getItem('discky_engine_mode') || 'local',
    geminiApiKey: localStorage.getItem('discky_gemini_key') || '',
    useGeminiEmbeddings: localStorage.getItem('discky_gemini_embeddings') === 'true',
    voiceEnabled: true,
    backendOnline: false,
    serverHasGeminiKey: false,
    databaseBackend: 'sqlite',
    vectorBackend: 'bm25_local',
    trainedDocs: [],
    chunkCount: 0,
    trainTab: 'upload',
    selectedFiles: [],
    sessions: JSON.parse(localStorage.getItem('discky_sessions') || '[]'),
    activeSessionId: null,
  };

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[m]));
  }

  function formatChatText(str) {
    return escapeHtml(str)
      .replace(/\*\*([^*]+)\*\*/g, '<strong class="text-white font-semibold">$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em class="text-neutral-300 italic">$1</em>');
  }

  function openModal(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('hidden');
    el.classList.add('flex');
  }

  function closeModal(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.add('hidden');
    el.classList.remove('flex');
  }

  function toggleSidebar(open) {
    const sidebar = document.getElementById('sidebar');
    const backdrop = document.getElementById('sidebarBackdrop');
    if (!sidebar || !backdrop) return;
    if (open) {
      sidebar.classList.remove('-translate-x-full');
      backdrop.classList.remove('hidden');
    } else {
      sidebar.classList.add('-translate-x-full');
      backdrop.classList.add('hidden');
    }
  }

  function scrollToBottom() {
    const container = document.getElementById('workspaceScroll');
    if (container) container.scrollTop = container.scrollHeight;
  }

  function updateStatusUI() {
    const titleEl = document.getElementById('sidebarTopicTitle');
    const metaEl = document.getElementById('sidebarTopicMeta');
    const headerBadgeEl = document.getElementById('headerChunkBadge');
    const engineBadge = document.getElementById('engineBadge');

    if (titleEl) titleEl.textContent = state.topicTitle || 'No Topic Trained';
    if (metaEl) {
      if (state.backendOnline) {
        metaEl.textContent =
          state.chunkCount > 0
            ? `${state.trainedDocs.length} doc(s) · ${state.chunkCount} chunks trained`
            : 'Ready — upload a document to train';
      } else {
        metaEl.textContent = 'Browser preview mode (start Python server to train files)';
      }
    }

    if (headerBadgeEl) {
      if (state.backendOnline && state.chunkCount > 0) {
        const dbLabel = state.databaseBackend === 'postgresql' ? 'Neon Postgres' : 'SQLite';
        const vecLabel = state.vectorBackend === 'chromadb' ? 'ChromaDB' : 'BM25';
        headerBadgeEl.textContent = `${state.chunkCount} chunks · ${dbLabel} · ${vecLabel}`;
      } else {
        headerBadgeEl.textContent = 'Zero-Hallucination Mode';
      }
    }

    if (engineBadge) {
      if (state.engineMode === 'gemini') {
        engineBadge.textContent = 'Gemini API';
        engineBadge.className =
          'text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-500/10 text-sky-400 border border-sky-500/20';
      } else {
        engineBadge.textContent = state.backendOnline ? 'Python RAG' : 'Local RAG';
        engineBadge.className =
          'text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20';
      }
    }
  }

  function renderSamplePrompts() {
    const container = document.getElementById('samplePromptsRow');
    if (!container) return;

    const session = state.sessions.find((s) => s.id === state.activeSessionId);
    const hasMessages = session && session.messages.length > 0;
    container.classList.toggle('hidden', Boolean(hasMessages));
    if (hasMessages) return;

    let prompts = [];
    if (state.topicTitle === PRESETS.discky.title) {
      prompts = PRESETS.discky.prompts;
    } else if (state.topicTitle === PRESETS.clinic.title) {
      prompts = PRESETS.clinic.prompts;
    } else if (/artificial intelligence/i.test(state.topicTitle)) {
      prompts = [
        { label: 'What technology does AI require?', query: 'What technology does AI require?', inScope: true },
        { label: 'What is Quill?', query: 'What is Quill?', inScope: true },
        { label: 'Disadvantages of AI?', query: 'What are the disadvantages of Artificial Intelligence?', inScope: true },
        { label: 'Capital of France? (Out of scope)', query: 'What is the capital of France?', inScope: false },
      ];
    } else {
      prompts = [
        {
          label: `Summarize ${state.topicTitle}`,
          query: `What are the main points in ${state.topicTitle}?`,
          inScope: true,
        },
        {
          label: 'Capital of France? (Out of scope test)',
          query: 'What is the capital of France?',
          inScope: false,
        },
      ];
    }

    container.innerHTML =
      `<span class="text-[11px] text-neutral-500 shrink-0">Try asking:</span>` +
      prompts
        .map((p) => {
          const dotColor = p.inScope ? 'bg-emerald-400' : 'bg-rose-500';
          const hoverClass = p.inScope
            ? 'hover:border-borderLight text-neutral-300'
            : 'hover:border-rose-500/40 text-neutral-400 hover:text-rose-300';
          return `
            <button type="button" data-sample-query="${escapeHtml(p.query)}"
              class="sample-prompt-btn shrink-0 text-[11px] px-2.5 py-1 rounded-full bg-surface hover:bg-surfaceHover border border-borderDark ${hoverClass} transition-colors flex items-center gap-1.5">
              <span class="w-1.5 h-1.5 rounded-full ${dotColor}"></span>
              ${escapeHtml(p.label)}
            </button>
          `;
        })
        .join('');

    container.querySelectorAll('.sample-prompt-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = btn.getAttribute('data-sample-query');
        if (q) sendPrompt(q);
      });
    });
  }

  function saveSessions() {
    localStorage.setItem('discky_sessions', JSON.stringify(state.sessions));
    renderHistorySidebar();
  }

  function createNewSession(skipRender = false) {
    const newSession = {
      id: 'sess_' + Date.now(),
      title: 'New Discky Session',
      updatedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      messages: [],
    };
    state.sessions.unshift(newSession);
    state.activeSessionId = newSession.id;
    saveSessions();
    if (!skipRender) {
      renderActiveSession();
      toggleSidebar(false);
      document.getElementById('userInput')?.focus();
    }
  }

  function switchSession(id) {
    state.activeSessionId = id;
    renderHistorySidebar();
    renderActiveSession();
    toggleSidebar(false);
  }

  function deleteSession(id) {
    state.sessions = state.sessions.filter((s) => s.id !== id);
    if (state.sessions.length === 0) {
      createNewSession();
    } else {
      if (state.activeSessionId === id) {
        state.activeSessionId = state.sessions[0].id;
      }
      saveSessions();
      renderActiveSession();
    }
  }

  function renderHistorySidebar() {
    const list = document.getElementById('historyList');
    const countEl = document.getElementById('historyCount');
    if (!list || !countEl) return;

    countEl.textContent = state.sessions.length;
    list.innerHTML = '';

    state.sessions.forEach((sess) => {
      const isActive = sess.id === state.activeSessionId;
      const item = document.createElement('div');
      item.className = `group flex items-center justify-between px-3 py-2.5 rounded-xl cursor-pointer transition-all text-xs ${
        isActive
          ? 'bg-surface border border-borderLight text-white font-medium'
          : 'text-neutral-400 hover:text-neutral-200 hover:bg-surface/50 border border-transparent'
      }`;

      item.innerHTML = `
        <div class="truncate pr-2">
          <div class="truncate">${escapeHtml(sess.title)}</div>
          <div class="text-[10px] text-neutral-600 mt-0.5">${escapeHtml(sess.updatedAt)} · ${sess.messages.length} msgs</div>
        </div>
        <button type="button" title="Delete session" class="delete-sess-btn opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-white/10 text-neutral-500 hover:text-rose-400 transition-opacity">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>
          </svg>
        </button>
      `;

      item.addEventListener('click', () => switchSession(sess.id));
      item.querySelector('.delete-sess-btn')?.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteSession(sess.id);
      });

      list.appendChild(item);
    });
  }

  function renderMessageHtml(msg) {
    if (msg.role === 'user') {
      return `
        <div class="flex justify-end">
          <div class="max-w-[82%] px-4 py-2.5 rounded-2xl rounded-br-sm bg-white text-black text-xs sm:text-sm font-medium shadow-md">
            ${escapeHtml(msg.text)}
          </div>
        </div>
      `;
    }

    let badgeHtml;
    if (msg.replyType === 'conversational') {
      badgeHtml = `<span class="inline-flex items-center gap-1 text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-md bg-sky-500/10 text-sky-400 border border-sky-500/20">
           <span class="w-1.5 h-1.5 rounded-full bg-sky-400"></span> Discky Assistant
         </span>`;
    } else if (msg.allowed) {
      badgeHtml = `<span class="inline-flex items-center gap-1 text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-md bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
           <span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span> Grounded in Document
         </span>`;
    } else {
      badgeHtml = `<span class="inline-flex items-center gap-1 text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-md bg-rose-500/10 text-rose-400 border border-rose-500/20">
           <span class="w-1.5 h-1.5 rounded-full bg-rose-400"></span> Out of Scope Blocked
         </span>`;
    }

    const sourcesHtml =
      msg.allowed && Array.isArray(msg.sources) && msg.sources.length > 0
        ? `<div class="pt-2 border-t border-borderDark/70 space-y-1">
             <div class="text-[10px] font-mono uppercase tracking-wider text-neutral-500">Matched Evidence</div>
             ${msg.sources
               .slice(0, 2)
               .map(
                 (s) => `
                 <div class="text-[11px] text-neutral-400 bg-obsidian/70 border border-borderDark rounded-lg px-2.5 py-1.5">
                   <span class="text-neutral-300 font-medium">${escapeHtml(s.source || 'Document')}:</span>
                   ${escapeHtml((s.snippet || '').slice(0, 160))}${(s.snippet || '').length > 160 ? '...' : ''}
                 </div>`
               )
               .join('')}
           </div>`
        : '';

    return `
      <div class="flex justify-start">
        <div class="max-w-[88%] p-4 rounded-2xl rounded-bl-sm bg-surface border ${
          msg.allowed ? 'border-borderDark' : 'border-rose-500/25'
        } shadow-lg space-y-2.5">
          <div class="flex items-center justify-between gap-3">
            ${badgeHtml}
            <span class="text-[10px] text-neutral-600 font-mono">${escapeHtml(msg.timestamp)}</span>
          </div>
          <div class="text-xs sm:text-sm text-neutral-200 leading-relaxed whitespace-pre-line">${formatChatText(msg.text)}</div>
          ${sourcesHtml}
        </div>
      </div>
    `;
  }

  function renderActiveSession() {
    const session = state.sessions.find((s) => s.id === state.activeSessionId);
    if (!session) return;

    const titleEl = document.getElementById('activeSessionTitle');
    const stream = document.getElementById('chatStream');
    const heroIntro = document.getElementById('heroIntroText');
    const heroSection = document.getElementById('heroSection');

    if (titleEl) titleEl.textContent = session.title;

    if (session.messages.length === 0) {
      heroIntro?.classList.remove('hidden');
      heroSection?.classList.remove('hero-compact');
      if (stream) stream.innerHTML = '';
    } else {
      heroIntro?.classList.add('hidden');
      heroSection?.classList.add('hero-compact');
      if (stream) stream.innerHTML = session.messages.map(renderMessageHtml).join('');
      scrollToBottom();
    }

    renderSamplePrompts();
  }

  async function handleFormSubmit(e) {
    e.preventDefault();
    const input = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');
    const query = input?.value.trim();
    if (!query) return;

    input.value = '';
    const session = state.sessions.find((s) => s.id === state.activeSessionId);
    if (!session) return;

    if (session.messages.length === 0) {
      session.title = query.length > 34 ? query.slice(0, 34) + '...' : query;
    }

    const priorHistory = session.messages.slice(-6);
    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    session.messages.push({ role: 'user', text: query, timestamp: now });
    session.updatedAt = now;
    saveSessions();
    renderActiveSession();

    const stream = document.getElementById('chatStream');
    const loaderId = 'loader_' + Date.now();
    stream?.insertAdjacentHTML(
      'beforeend',
      `
      <div id="${loaderId}" class="flex justify-start">
        <div class="px-4 py-3 rounded-2xl bg-surface border border-borderDark text-xs text-neutral-400 flex items-center gap-2">
          <span class="w-1.5 h-1.5 rounded-full bg-neutral-400 animate-ping"></span>
          Thinking...
        </div>
      </div>
      `
    );
    scrollToBottom();
    if (sendBtn) sendBtn.disabled = true;

    let result;
    try {
      result = await askQuestion({
        query,
        engineMode: state.engineMode,
        geminiApiKey: state.geminiApiKey,
        sessionId: session.id,
        history: priorHistory,
        topicTitle: state.topicTitle,
        topicContent: state.topicContent,
        refusalMessage: state.refusalMessage,
        backendOnline: state.backendOnline,
      });
    } catch (err) {
      result = {
        allowed: false,
        reply_type: 'refusal',
        answer: `Error: ${err.message}`,
        sources: [],
      };
    } finally {
      if (sendBtn) sendBtn.disabled = false;
      document.getElementById(loaderId)?.remove();
    }

    session.messages.push({
      role: 'ai',
      text: result.answer,
      allowed: Boolean(result.allowed),
      replyType: result.reply_type || (result.allowed ? 'grounded' : 'refusal'),
      sources: result.sources || [],
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    });
    saveSessions();
    renderActiveSession();

    if (state.voiceEnabled) {
      window.DisckyMascot.speakText(result.answer, true);
    }
  }

  function sendPrompt(text) {
    const input = document.getElementById('userInput');
    const form = document.getElementById('chatForm');
    if (!input || !form) return;
    input.value = text;
    form.dispatchEvent(new Event('submit', { cancelable: true }));
  }

  function toggleVoice() {
    state.voiceEnabled = !state.voiceEnabled;
    document.getElementById('voiceIconOn')?.classList.toggle('hidden', !state.voiceEnabled);
    document.getElementById('voiceIconOff')?.classList.toggle('hidden', state.voiceEnabled);
    const label = document.getElementById('voiceStatusLabel');
    if (label) label.textContent = state.voiceEnabled ? 'Voice On' : 'Muted';
    if (!state.voiceEnabled && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }

  /* ---- Train Document Modal ---- */
  function switchTrainTab(tab) {
    state.trainTab = tab;
    const uploadTabBtn = document.getElementById('tabUploadBtn');
    const textTabBtn = document.getElementById('tabTextBtn');
    const uploadPanel = document.getElementById('uploadPanel');
    const textPanel = document.getElementById('textPanel');

    if (tab === 'upload') {
      uploadTabBtn.className =
        'px-3 py-1.5 rounded-lg text-xs font-medium bg-white text-black transition-colors';
      textTabBtn.className =
        'px-3 py-1.5 rounded-lg text-xs font-medium text-neutral-400 hover:text-white transition-colors';
      uploadPanel?.classList.remove('hidden');
      textPanel?.classList.add('hidden');
    } else {
      textTabBtn.className =
        'px-3 py-1.5 rounded-lg text-xs font-medium bg-white text-black transition-colors';
      uploadTabBtn.className =
        'px-3 py-1.5 rounded-lg text-xs font-medium text-neutral-400 hover:text-white transition-colors';
      textPanel?.classList.remove('hidden');
      uploadPanel?.classList.add('hidden');
    }
  }

  function renderTrainedDocsList() {
    const listEl = document.getElementById('trainedDocsList');
    if (!listEl) return;
    if (!state.backendOnline || state.trainedDocs.length === 0) {
      listEl.innerHTML = `<span class="text-[11px] text-neutral-500">No document files indexed yet.</span>`;
      return;
    }
    listEl.innerHTML = state.trainedDocs
      .map(
        (doc) => `
        <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-obsidian border border-borderDark text-[11px] text-neutral-300">
          <span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
          ${escapeHtml(doc.filename)}
          <span class="text-neutral-500 font-mono">(${doc.chunks})</span>
        </span>
      `
      )
      .join('');
  }

  function openKnowledgeModal() {
    document.getElementById('topicTitleInput').value = state.topicTitle;
    document.getElementById('topicContentInput').value = state.topicContent;
    document.getElementById('refusalMessageInput').value = state.refusalMessage;
    document.getElementById('trainStatusFeedback').textContent = '';
    renderTrainedDocsList();
    switchTrainTab(state.backendOnline ? state.trainTab : 'text');
    openModal('knowledgeModal');
  }

  function loadPresetTopic(key) {
    const preset = PRESETS[key];
    if (!preset) return;
    document.getElementById('topicTitleInput').value = preset.title;
    document.getElementById('topicContentInput').value = preset.content;
    document.getElementById('refusalMessageInput').value = preset.refusal;
  }

  async function saveKnowledgeBase() {
    const topicTitle =
      document.getElementById('topicTitleInput').value.trim() || 'Custom Knowledge Topic';
    const content = document.getElementById('topicContentInput').value.trim();
    const refusalMessage =
      document.getElementById('refusalMessageInput').value.trim() ||
      `I'm Discky, and I am strictly trained on ${topicTitle}—I cannot answer questions outside that document.`;
    const replaceExisting = document.getElementById('replaceDocsCheckbox')?.checked ?? true;
    const feedback = document.getElementById('trainStatusFeedback');
    const saveBtn = document.getElementById('saveTrainBtn');

    if (state.trainTab === 'upload' && state.selectedFiles.length === 0) {
      if (feedback) feedback.textContent = 'Please select at least one document file (.pdf, .docx, .txt, .md, .json, .csv).';
      return;
    }

    if (state.trainTab === 'text' && !content) {
      if (feedback) feedback.textContent = 'Please paste some document text or select a preset.';
      return;
    }

    if (saveBtn) saveBtn.disabled = true;
    if (feedback) feedback.textContent = 'Training Discky on your document...';

    try {
      if (state.backendOnline) {
        let status;
        if (state.trainTab === 'upload') {
          status = await trainFiles({
            files: state.selectedFiles,
            topicTitle,
            refusalMessage,
            replaceExisting,
            geminiApiKey: state.geminiApiKey,
            useGeminiEmbeddings: state.useGeminiEmbeddings,
          });
          state.selectedFiles = [];
          const fileInput = document.getElementById('docFileInput');
          if (fileInput) fileInput.value = '';
          const fileLabel = document.getElementById('selectedFilesLabel');
          if (fileLabel) fileLabel.textContent = 'Drop .pdf, .docx, .txt, .md, .json, or .csv here or click to browse';
        } else {
          status = await trainText({
            topicTitle,
            content,
            refusalMessage,
            replaceExisting,
            geminiApiKey: state.geminiApiKey,
            useGeminiEmbeddings: state.useGeminiEmbeddings,
          });
        }
        applyServerStatus(status);
      } else {
        state.topicTitle = topicTitle;
        state.topicContent = content;
        state.refusalMessage = refusalMessage;
      }

      localStorage.setItem('discky_topic_title', state.topicTitle);
      localStorage.setItem('discky_topic_content', state.topicContent);
      localStorage.setItem('discky_refusal_msg', state.refusalMessage);

      updateStatusUI();
      renderSamplePrompts();
      closeModal('knowledgeModal');
      window.DisckyMascot.speakText(
        `Training complete! Discky is now locked to ${state.topicTitle}.`,
        state.voiceEnabled
      );
    } catch (err) {
      if (feedback) feedback.textContent = `Training error: ${err.message}`;
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  }

  /* ---- Engine Settings Modal ---- */
  function selectEngineMode(mode) {
    state.engineMode = mode;
    const localBtn = document.getElementById('modeLocalBtn');
    const geminiBtn = document.getElementById('modeGeminiBtn');
    const keyBox = document.getElementById('geminiKeyContainer');

    if (mode === 'local') {
      if (localBtn)
        localBtn.className = 'p-3 rounded-xl border text-left transition-all border-white bg-surface';
      if (geminiBtn)
        geminiBtn.className =
          'p-3 rounded-xl border text-left transition-all border-borderDark bg-obsidian';
      keyBox?.classList.add('hidden');
    } else {
      if (geminiBtn)
        geminiBtn.className = 'p-3 rounded-xl border text-left transition-all border-white bg-surface';
      if (localBtn)
        localBtn.className =
          'p-3 rounded-xl border text-left transition-all border-borderDark bg-obsidian';
      keyBox?.classList.remove('hidden');
    }
  }

  function openSettingsModal() {
    selectEngineMode(state.engineMode);
    const keyInput = document.getElementById('geminiApiKeyInput');
    const serverKeyHint = document.getElementById('serverGeminiKeyHint');
    const embCheck = document.getElementById('geminiEmbeddingsCheckbox');
    if (keyInput) keyInput.value = state.geminiApiKey;
    if (embCheck) embCheck.checked = state.useGeminiEmbeddings;
    if (serverKeyHint) {
      serverKeyHint.classList.toggle('hidden', !state.serverHasGeminiKey);
    }
    openModal('settingsModal');
  }

  function saveEngineSettings() {
    state.geminiApiKey = document.getElementById('geminiApiKeyInput').value.trim();
    state.useGeminiEmbeddings = Boolean(
      document.getElementById('geminiEmbeddingsCheckbox')?.checked
    );
    localStorage.setItem('discky_engine_mode', state.engineMode);
    localStorage.setItem('discky_gemini_key', state.geminiApiKey);
    localStorage.setItem('discky_gemini_embeddings', String(state.useGeminiEmbeddings));
    updateStatusUI();
    closeModal('settingsModal');
  }

  function applyServerStatus(status) {
    if (!status) return;
    state.backendOnline = true;
    state.serverHasGeminiKey = Boolean(status.gemini_configured);
    state.databaseBackend = status.database_backend || 'sqlite';
    state.vectorBackend = status.vector_backend || 'bm25_local';
    state.topicTitle = status.topic_title || state.topicTitle;
    state.refusalMessage = status.refusal_message || state.refusalMessage;
    state.trainedDocs = status.documents || [];
    state.chunkCount = status.total_chunks || 0;
  }

  function bindEvents() {
    document.getElementById('sidebarBackdrop')?.addEventListener('click', () => toggleSidebar(false));
    document.getElementById('openSidebarBtn')?.addEventListener('click', () => toggleSidebar(true));
    document.getElementById('closeSidebarBtn')?.addEventListener('click', () => toggleSidebar(false));
    document.getElementById('newSessionBtn')?.addEventListener('click', () => createNewSession());

    document.getElementById('sidebarKnowledgeBtn')?.addEventListener('click', openKnowledgeModal);
    document.getElementById('headerTrainBtn')?.addEventListener('click', openKnowledgeModal);
    document.getElementById('openSettingsBtn')?.addEventListener('click', openSettingsModal);
    document.getElementById('voiceToggleBtn')?.addEventListener('click', toggleVoice);

    document.getElementById('mascotContainer')?.addEventListener('click', () => {
      window.DisckyMascot.triggerWakeRobot(state.voiceEnabled);
    });
    document.getElementById('tactileKeyBtn')?.addEventListener('click', () => {
      window.DisckyMascot.triggerWakeRobot(state.voiceEnabled);
    });

    document.getElementById('chatForm')?.addEventListener('submit', handleFormSubmit);

    // Knowledge Modal controls
    document.getElementById('closeKnowledgeModalBtn')?.addEventListener('click', () => closeModal('knowledgeModal'));
    document.getElementById('cancelKnowledgeBtn')?.addEventListener('click', () => closeModal('knowledgeModal'));
    document.getElementById('saveTrainBtn')?.addEventListener('click', saveKnowledgeBase);
    document.getElementById('tabUploadBtn')?.addEventListener('click', () => switchTrainTab('upload'));
    document.getElementById('tabTextBtn')?.addEventListener('click', () => switchTrainTab('text'));
    document.getElementById('presetDisckyBtn')?.addEventListener('click', () => loadPresetTopic('discky'));
    document.getElementById('presetClinicBtn')?.addEventListener('click', () => loadPresetTopic('clinic'));

    document.getElementById('toggleAdvancedTrainBtn')?.addEventListener('click', () => {
      document.getElementById('advancedTrainPanel')?.classList.toggle('hidden');
    });

    document.getElementById('clearDocsBtn')?.addEventListener('click', async () => {
      if (!state.backendOnline) return;
      const status = await clearTrainedData();
      applyServerStatus(status);
      renderTrainedDocsList();
      updateStatusUI();
    });

    const dropZone = document.getElementById('docDropZone');
    const fileInput = document.getElementById('docFileInput');
    const fileLabel = document.getElementById('selectedFilesLabel');

    const handleFiles = (files) => {
      state.selectedFiles = Array.from(files || []);
      if (fileLabel) {
        fileLabel.textContent =
          state.selectedFiles.length > 0
            ? state.selectedFiles.map((f) => f.name).join(', ')
            : 'Drop .pdf, .docx, .txt, .md, .json, or .csv here or click to browse';
      }
    };

    dropZone?.addEventListener('click', () => fileInput?.click());
    dropZone?.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('border-white/50');
    });
    dropZone?.addEventListener('dragleave', () => {
      dropZone.classList.remove('border-white/50');
    });
    dropZone?.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('border-white/50');
      handleFiles(e.dataTransfer?.files);
    });
    fileInput?.addEventListener('change', (e) => handleFiles(e.target.files));

    // Settings Modal controls
    document.getElementById('closeSettingsModalBtn')?.addEventListener('click', () => closeModal('settingsModal'));
    document.getElementById('cancelSettingsBtn')?.addEventListener('click', () => closeModal('settingsModal'));
    document.getElementById('saveSettingsBtn')?.addEventListener('click', saveEngineSettings);
    document.getElementById('modeLocalBtn')?.addEventListener('click', () => selectEngineMode('local'));
    document.getElementById('modeGeminiBtn')?.addEventListener('click', () => selectEngineMode('gemini'));

    window.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        createNewSession();
      }
    });
  }

  async function boot() {
    bindEvents();
    const status = await checkBackendHealth();
    if (status) {
      applyServerStatus(status);
    }
    updateStatusUI();

    if (state.sessions.length === 0) {
      createNewSession(true);
    } else {
      state.activeSessionId = state.sessions[0].id;
    }
    renderHistorySidebar();
    renderActiveSession();
  }

  boot();
})();
