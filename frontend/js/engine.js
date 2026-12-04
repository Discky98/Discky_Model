/**
 * Inference & training bridge for Discky.
 * Talks to the Python FastAPI backend when available, with a local browser fallback.
 */
(function initEngineModule() {
  const PRESETS = {
    discky: {
      title: 'Discky Core Documentation',
      refusal:
        "I'm Discky, and I am strictly trained on Discky Core Documentation—I cannot answer questions outside that topic.",
      content: `Product Name: Discky (pronounced Disk) Local Voice & Strict-Topic AI.
Activation Shortcut: Hold the Alt key (on Windows/Linux) or Option key (on macOS) or click the Discky mechanical key to wake the assistant.
Privacy & Cloud Policy: Discky runs 100% locally on your device. Discky NEVER sends your voice audio or transcriptions to the cloud.
Supported Platforms: macOS, Windows (x64 and ARM64), Linux, and Mobile companion.
Installation: Download the x64/ARM64 installer or run the PowerShell command 'irm https://anoma.ly/discky | iex'.
Pricing: Discky Personal is free forever for local dictation. Discky Pro is $12/month for custom vocabulary macros.`,
      prompts: [
        { label: 'What shortcut activates Discky?', query: 'What shortcut activates Discky voice dictation?', inScope: true },
        { label: 'Is voice data sent to the cloud?', query: 'Does Discky send my voice data to the cloud?', inScope: true },
        { label: 'Capital of France? (Out of scope)', query: 'What is the capital of France?', inScope: false },
      ],
    },
    clinic: {
      title: 'Obsidian Dental Studio Policy',
      refusal:
        "I'm Discky, and I can only assist with Obsidian Dental Studio services, hours, and booking policies.",
      content: `Clinic Name: Obsidian Dental Studio.
Operating Hours: Monday to Friday from 8:00 AM to 6:00 PM, Saturday 9:00 AM to 2:00 PM. Closed on Sundays.
Location: 420 Mercer Street, Suite 300.
Services & Pricing: Routine Teeth Cleaning ($120), Laser Whitening ($350), Emergency Exam ($95), Invisalign Consultation (Free).
Insurance: We accept Delta Dental, Cigna, Aetna, and MetLife.
Cancellation Policy: Please notify us at least 24 hours before your appointment to avoid a $50 late cancellation fee.`,
      prompts: [
        { label: 'What are the clinic hours?', query: 'What are the operating hours?', inScope: true },
        { label: 'How much is teeth cleaning?', query: 'How much does routine teeth cleaning cost?', inScope: true },
        { label: 'Who won the World Cup? (Out of scope)', query: 'Who won the World Cup?', inScope: false },
      ],
    },
  };

  function evaluateLocalFallback(query, topicContent, refusalMessage) {
    const stopWords = new Set([
      'what', 'is', 'the', 'a', 'an', 'how', 'do', 'does', 'i', 'to', 'for',
      'of', 'in', 'on', 'my', 'can', 'you', 'tell', 'me', 'about', 'are', 'with', 'it',
    ]);
    const tokens = query
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, '')
      .split(/\s+/)
      .filter((w) => w.length > 2 && !stopWords.has(w));

    if (tokens.length === 0) {
      return { allowed: false, answer: refusalMessage, sources: [] };
    }

    const lines = (topicContent || '')
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);

    const scoredLines = lines
      .map((line) => {
        const lowerLine = line.toLowerCase();
        let score = 0;
        tokens.forEach((tok) => {
          if (lowerLine.includes(tok)) score += 1;
        });
        return { line, score };
      })
      .filter((item) => item.score > 0)
      .sort((a, b) => b.score - a.score);

    if (scoredLines.length === 0) {
      return { allowed: false, answer: refusalMessage, sources: [] };
    }

    const topFacts = scoredLines.slice(0, 2).map((m) => m.line);
    return {
      allowed: true,
      answer: topFacts.join(' '),
      sources: topFacts.map((text) => ({ source: 'Browser Context', snippet: text })),
    };
  }

  async function checkBackendHealth() {
    if (window.location.protocol === 'file:') return null;
    try {
      const res = await fetch('/api/status');
      if (!res.ok) return null;
      return await res.json();
    } catch (_err) {
      return null;
    }
  }

  async function askQuestion({ query, engineMode, geminiApiKey, sessionId, history, topicTitle, topicContent, refusalMessage, backendOnline }) {
    if (backendOnline) {
      const cleanHistory = Array.isArray(history)
        ? history.slice(-6).map((m) => ({ role: m.role, text: m.text }))
        : [];
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          engine_mode: engineMode,
          gemini_api_key: geminiApiKey || undefined,
          session_id: sessionId || undefined,
          history: cleanHistory,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Backend query failed');
      }
      return await res.json();
    }

    // Fallback when opened directly as a static file without Python server
    if (engineMode === 'gemini') throw new Error('Start the Python server to use Gemini.');
    return evaluateLocalFallback(query, topicContent, refusalMessage);
  }

  async function trainText({ topicTitle, content, refusalMessage, replaceExisting, geminiApiKey, useGeminiEmbeddings }) {
    const res = await fetch('/api/train/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topic_title: topicTitle,
        content,
        refusal_message: refusalMessage,
        replace_existing: replaceExisting,
        gemini_api_key: geminiApiKey || undefined,
        use_gemini_embeddings: Boolean(useGeminiEmbeddings),
      }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Training failed');
    }
    return await res.json();
  }

  async function trainFiles({ files, topicTitle, refusalMessage, replaceExisting, geminiApiKey, useGeminiEmbeddings }) {
    const formData = new FormData();
    Array.from(files).forEach((file) => formData.append('files', file));
    formData.append('topic_title', topicTitle);
    formData.append('refusal_message', refusalMessage);
    formData.append('replace_existing', String(replaceExisting));
    formData.append('use_gemini_embeddings', String(Boolean(useGeminiEmbeddings)));
    if (geminiApiKey) formData.append('gemini_api_key', geminiApiKey);

    const res = await fetch('/api/train/upload', {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Document upload & training failed');
    }
    return await res.json();
  }

  async function clearTrainedData() {
    const res = await fetch('/api/documents', { method: 'DELETE' });
    if (!res.ok) {
      throw new Error('Failed to clear trained documents');
    }
    return await res.json();
  }

  window.DisckyEngine = {
    PRESETS,
    checkBackendHealth,
    askQuestion,
    trainText,
    trainFiles,
    clearTrainedData,
  };
})();
