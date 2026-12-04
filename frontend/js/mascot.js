/**
 * Cursor-tracking SVG mascot animations, blinking, and Web Speech synthesis.
 */
(function initMascotModule() {
  const mascotSvg = document.getElementById('hexMascotSvg');
  const leftPupil = document.getElementById('leftPupil');
  const rightPupil = document.getElementById('rightPupil');
  const mascotFaceGroup = document.getElementById('mascotFaceGroup');
  const leftEyelid = document.getElementById('leftEyelid');
  const rightEyelid = document.getElementById('rightEyelid');

  let currentOffsetX = 0;
  let currentOffsetY = 0;
  let speechTimeout = null;

  function animateMascotEyes() {
    if (mascotSvg && leftPupil && rightPupil && mascotFaceGroup) {
      const rect = mascotSvg.getBoundingClientRect();
      const centerX = rect.left + rect.width / 2;
      const centerY = rect.top + rect.height / 2;

      const dx = window.DisckyPointer.x - centerX;
      const dy = window.DisckyPointer.y - centerY;
      const angle = Math.atan2(dy, dx);
      const distance = Math.min(Math.hypot(dx, dy) / 28, 5.2);

      const goalX = Math.cos(angle) * distance;
      const goalY = Math.sin(angle) * distance;

      currentOffsetX += (goalX - currentOffsetX) * 0.16;
      currentOffsetY += (goalY - currentOffsetY) * 0.16;

      leftPupil.setAttribute(
        'transform',
        `translate(${currentOffsetX.toFixed(2)}, ${currentOffsetY.toFixed(2)})`
      );
      rightPupil.setAttribute(
        'transform',
        `translate(${currentOffsetX.toFixed(2)}, ${currentOffsetY.toFixed(2)})`
      );
      mascotFaceGroup.style.transform = `translate(${(currentOffsetX * 0.45).toFixed(2)}px, ${(currentOffsetY * 0.45).toFixed(2)}px)`;
    }
    requestAnimationFrame(animateMascotEyes);
  }

  function scheduleBlink() {
    if (!leftEyelid || !rightEyelid) return;
    const nextBlink = 2600 + Math.random() * 3800;
    setTimeout(() => {
      leftEyelid.style.transform = 'scaleY(1)';
      rightEyelid.style.transform = 'scaleY(1)';
      setTimeout(() => {
        leftEyelid.style.transform = 'scaleY(0)';
        rightEyelid.style.transform = 'scaleY(0)';
        scheduleBlink();
      }, 115);
    }, nextBlink);
  }

  function formatForSpeech(text) {
    return text
      .replace(/\*\*/g, '')
      .replace(/\*/g, '')
      .replace(/\bDiscky\b/gi, 'Disk');
  }

  function speakText(text, voiceEnabled = true) {
    const bubble = document.getElementById('mascotSpeechBubble');
    const speechTextEl = document.getElementById('mascotSpeechText');
    const mascotContainer = document.getElementById('mascotContainer');
    const leftBrow = document.getElementById('leftBrow');
    const rightBrow = document.getElementById('rightBrow');
    const mouth = document.getElementById('mascotMouth');
    if (!bubble || !speechTextEl || !mascotContainer) return;

    const cleanPlain = text.replace(/\*\*/g, '').replace(/\*/g, '').replace(/\n+/g, ' ');
    const preview = cleanPlain.length > 140 ? cleanPlain.slice(0, 137) + '...' : cleanPlain;
    speechTextEl.textContent = `"${preview}"`;
    bubble.classList.remove('opacity-0', 'translate-y-2');
    bubble.classList.add('opacity-100', 'translate-y-0');

    mascotContainer.classList.remove('mascot-idle');
    mascotContainer.classList.add('mascot-speaking');
    if (leftBrow && rightBrow) {
      leftBrow.setAttribute('transform', 'translate(0, -3)');
      rightBrow.setAttribute('transform', 'translate(0, -3)');
      leftBrow.setAttribute('opacity', '0.9');
      rightBrow.setAttribute('opacity', '0.9');
    }
    if (mouth) {
      mouth.setAttribute('d', 'M102 85 Q110 95 118 85');
    }

    clearTimeout(speechTimeout);

    const finishSpeakingUI = () => {
      mascotContainer.classList.remove('mascot-speaking');
      mascotContainer.classList.add('mascot-idle');
      if (leftBrow && rightBrow) {
        leftBrow.setAttribute('transform', 'translate(0, 0)');
        rightBrow.setAttribute('transform', 'translate(0, 0)');
        leftBrow.setAttribute('opacity', '0.35');
        rightBrow.setAttribute('opacity', '0.35');
      }
      if (mouth) {
        mouth.setAttribute('d', 'M103 86 Q110 92 117 86');
      }
      speechTimeout = setTimeout(() => {
        bubble.classList.add('opacity-0', 'translate-y-2');
        bubble.classList.remove('opacity-100', 'translate-y-0');
      }, 2800);
    };

    if (voiceEnabled && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(formatForSpeech(text));
        utterance.rate = 1.03;
        utterance.pitch = 1.05;
        const voices = window.speechSynthesis.getVoices();
        const preferred = voices.find((v) =>
          /Google US English|Samantha|Daniel|Alex/i.test(v.name)
        );
        if (preferred) utterance.voice = preferred;
        utterance.onend = finishSpeakingUI;
        utterance.onerror = finishSpeakingUI;
        window.speechSynthesis.speak(utterance);
      } catch (_err) {
        setTimeout(finishSpeakingUI, 2000);
      }
    } else {
      setTimeout(finishSpeakingUI, 2000);
    }
  }

  function triggerWakeRobot(voiceEnabled = true) {
    const keyBtn = document.getElementById('tactileKeyBtn');
    if (keyBtn) {
      keyBtn.classList.add('pressed');
      setTimeout(() => keyBtn.classList.remove('pressed'), 140);
    }
    speakText(
      "Hi, I'm Discky, your document-trained AI assistant. Ask me anything from your trained files!",
      voiceEnabled
    );
    document.getElementById('userInput')?.focus();
  }

  requestAnimationFrame(animateMascotEyes);
  scheduleBlink();

  window.DisckyMascot = {
    speakText,
    triggerWakeRobot,
  };
})();
