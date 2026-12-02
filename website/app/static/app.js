/**
 * EduSwara Gamified Study Platform (AI Quiz & Exam Engine)
 * - 20-Second Countdown Timer with sound
 * - Streak Flame Multipliers (x1, x2, x3, x4)
 * - Power-Ups: 50:50, Time Freeze, Double Coins
 * - Post-Game Victory Podium & Rewards
 * - Concept Flashcards & Grounded AI Tutor
 */

document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) window.lucide.createIcons();

  // ==========================================
  // 🪙 REWARD & AUDIO ENGINE
  // ==========================================
  class RewardEngine {
    constructor() {
      this.coins = parseInt(localStorage.getItem("cr_coins") || "120");
      this.xp = parseInt(localStorage.getItem("cr_xp") || "40");
      this.streakDays = parseInt(localStorage.getItem("cr_streak_days") || "1");
      this.flippedCards = new Set();
      this.audioCtx = null;
      this.initUI();
    }

    getAudioContext() {
      if (!this.audioCtx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) this.audioCtx = new AudioCtx();
      }
      if (this.audioCtx && this.audioCtx.state === "suspended") {
        this.audioCtx.resume();
      }
      return this.audioCtx;
    }

    playDing() {
      try {
        const ctx = this.getAudioContext();
        if (!ctx) return;
        const now = ctx.currentTime;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        osc.type = "triangle";
        osc.frequency.setValueAtTime(880, now); // A5
        osc.frequency.setValueAtTime(1318.5, now + 0.08); // E6

        gain.gain.setValueAtTime(0.2, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.4);

        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now);
        osc.stop(now + 0.42);
      } catch (e) {
        console.warn(e);
      }
    }

    playBuzz() {
      try {
        const ctx = this.getAudioContext();
        if (!ctx) return;
        const now = ctx.currentTime;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(180, now);
        osc.frequency.linearRampToValueAtTime(110, now + 0.25);

        gain.gain.setValueAtTime(0.25, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.3);

        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now);
        osc.stop(now + 0.32);
      } catch (e) {
        console.warn(e);
      }
    }

    playFanfare() {
      try {
        const ctx = this.getAudioContext();
        if (!ctx) return;
        const notes = [523.25, 659.25, 783.99, 1046.50];
        notes.forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          const time = ctx.currentTime + idx * 0.1;
          osc.frequency.value = freq;
          gain.gain.setValueAtTime(0.2, time);
          gain.gain.exponentialRampToValueAtTime(0.001, time + 0.35);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(time);
          osc.stop(time + 0.36);
        });
      } catch (e) {
        console.warn(e);
      }
    }

    awardCoins(amount, reason = "Reward") {
      this.coins += amount;
      this.xp += Math.round(amount * 1.2);
      localStorage.setItem("cr_coins", this.coins.toString());
      localStorage.setItem("cr_xp", this.xp.toString());

      this.playDing();
      this.updateUI();
      this.showFloater(`+${amount} Coins 🪙`, reason);
    }

    spendCoins(amount, item) {
      if (this.coins < amount) {
        alert("Not enough coins! Win quizzes to earn more.");
        return false;
      }
      this.coins -= amount;
      localStorage.setItem("cr_coins", this.coins.toString());
      this.updateUI();
      this.showFloater(`-${amount} Coins`, `Purchased ${item}`);
      return true;
    }

    showFloater(headline, subtext) {
      const container = document.getElementById("reward-floater-container");
      if (!container) return;

      const toast = document.createElement("div");
      toast.className = "reward-float glass-panel px-4 py-2.5 rounded-2xl border border-amber-500/40 shadow-2xl flex items-center gap-3 text-xs bg-slate-900/90";
      toast.innerHTML = `
        <span class="text-xl">🪙</span>
        <div>
          <div class="font-black text-amber-300">${headline}</div>
          <div class="text-[10px] text-slate-400 font-medium">${subtext}</div>
        </div>
      `;
      container.appendChild(toast);
      setTimeout(() => toast.remove(), 1800);
    }

    getLevelInfo() {
      if (this.xp < 100) return { level: 1, title: "Novice Scholar", pct: this.xp };
      if (this.xp < 250) return { level: 2, title: "Concept Apprentice", pct: ((this.xp - 100) / 150) * 100 };
      if (this.xp < 500) return { level: 3, title: "Grounded Master", pct: ((this.xp - 250) / 250) * 100 };
      return { level: 4, title: "Grandmaster Scholar", pct: 100 };
    }

    initUI() {
      this.updateUI();
      const shopBtn = document.getElementById("open-shop-btn");
      const walletBtn = document.getElementById("coin-wallet-btn");
      const shopModal = document.getElementById("reward-shop-modal");
      const closeShopBtn = document.getElementById("close-shop-btn");

      if (shopBtn) shopBtn.addEventListener("click", () => shopModal.classList.remove("hidden"));
      if (walletBtn) walletBtn.addEventListener("click", () => shopModal.classList.remove("hidden"));
      if (closeShopBtn) closeShopBtn.addEventListener("click", () => shopModal.classList.add("hidden"));

      document.querySelectorAll(".buy-item-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cost = parseInt(btn.dataset.cost);
          const item = btn.dataset.item;
          if (this.spendCoins(cost, item)) {
            btn.innerHTML = "<span>✓ Unlocked</span>";
            btn.classList.add("opacity-50", "pointer-events-none");
          }
        });
      });
    }

    updateUI() {
      const coinEl = document.getElementById("user-coin-balance");
      const streakEl = document.getElementById("user-streak-days");
      const lvlNumEl = document.getElementById("user-level-num");
      const lvlTitleEl = document.getElementById("user-level-title");
      const xpBar = document.getElementById("user-xp-bar");

      if (coinEl) coinEl.textContent = this.coins;
      if (streakEl) streakEl.textContent = this.streakDays;

      const info = this.getLevelInfo();
      if (lvlNumEl) lvlNumEl.textContent = info.level;
      if (lvlTitleEl) lvlTitleEl.textContent = info.title;
      if (xpBar) xpBar.style.width = `${Math.min(info.pct, 100)}%`;
    }
  }

  const rewards = new RewardEngine();

  // ==========================================
  // 🧭 SUB-VIEW NAVIGATION
  // ==========================================
  const views = {
    test: { btn: document.getElementById("nav-btn-test"), view: document.getElementById("view-test") },
    cards: { btn: document.getElementById("nav-btn-cards"), view: document.getElementById("view-cards") },
    guide: { btn: document.getElementById("nav-btn-guide"), view: document.getElementById("view-guide") },
  };

  function switchView(targetKey) {
    Object.keys(views).forEach((key) => {
      const item = views[key];
      if (!item.btn || !item.view) return;
      if (key === targetKey) {
        item.btn.className = "px-4 py-2 rounded-xl text-xs font-semibold glass-nav-active transition flex items-center gap-2";
        item.view.classList.remove("hidden");
      } else {
        item.btn.className = "px-4 py-2 rounded-xl text-xs font-medium text-slate-400 hover:text-white glass-nav-btn transition flex items-center gap-2";
        item.view.classList.add("hidden");
      }
    });
    if (window.lucide) window.lucide.createIcons();
  }

  views.test.btn.addEventListener("click", () => switchView("test"));
  views.cards.btn.addEventListener("click", () => {
    switchView("cards");
    loadFlashcards();
  });
  views.guide.btn.addEventListener("click", () => {
    switchView("guide");
    loadStudyGuide();
  });

  // ==========================================
  // 📤 DOCUMENT UPLOAD
  // ==========================================
  const fileInput = document.getElementById("study-file-input");
  const fileNameDisplay = document.getElementById("selected-file-name");
  const rawNotesInput = document.getElementById("raw-notes-input");
  const uploadSubjectInput = document.getElementById("upload-subject-input");
  const uploadSubmitBtn = document.getElementById("upload-submit-btn");
  const uploadStatusAlert = document.getElementById("upload-status-alert");
  const uploadStatusMessage = document.getElementById("upload-status-message");
  const uploadStatusBadge = document.getElementById("upload-status-badge");

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length > 0 && fileNameDisplay) {
        fileNameDisplay.textContent = `Selected: ${fileInput.files[0].name}`;
        fileNameDisplay.classList.remove("hidden");
      }
    });
  }

  if (uploadSubmitBtn) {
    uploadSubmitBtn.addEventListener("click", async () => {
      const hasFile = fileInput && fileInput.files.length > 0;
      const hasRaw = rawNotesInput && rawNotesInput.value.trim().length > 0;

      if (!hasFile && !hasRaw) {
        alert("Please upload a file (.pdf, .docx, .txt) or paste study notes.");
        return;
      }

      uploadSubmitBtn.disabled = true;
      uploadSubmitBtn.innerHTML = `<span class="animate-spin mr-1">◌</span> Indexing Material...`;

      const formData = new FormData();
      if (hasFile) formData.append("file", fileInput.files[0]);
      if (hasRaw) formData.append("raw_text", rawNotesInput.value.trim());
      formData.append("subject", (uploadSubjectInput && uploadSubjectInput.value.trim()) || "General Subject");

      try {
        const resp = await fetch("/api/study/upload", { method: "POST", body: formData });
        if (!resp.ok) {
          const err = await resp.json();
          throw new Error(err.detail || "Upload failed");
        }

        const res = await resp.json();
        if (uploadStatusAlert) {
          uploadStatusAlert.className = "mt-4 p-3 rounded-xl text-xs font-medium flex items-center justify-between bg-emerald-500/10 text-emerald-400 border border-emerald-500/25";
          uploadStatusAlert.classList.remove("hidden");
        }
        if (uploadStatusMessage) uploadStatusMessage.textContent = `✓ ${res.message}`;
        if (uploadStatusBadge) uploadStatusBadge.textContent = `${res.total_documents} chunks ready`;

        rewards.awardCoins(30, "Document Ingested! 📚");

        if (rawNotesInput) rawNotesInput.value = "";
        if (fileInput) fileInput.value = "";
        if (fileNameDisplay) fileNameDisplay.classList.add("hidden");

        // Auto-start game!
        startGame();
      } catch (err) {
        if (uploadStatusAlert) {
          uploadStatusAlert.className = "mt-4 p-3 rounded-xl text-xs font-medium flex items-center justify-between bg-rose-500/10 text-rose-400 border border-rose-500/25";
          uploadStatusAlert.classList.remove("hidden");
        }
        if (uploadStatusMessage) uploadStatusMessage.textContent = `Error: ${err.message}`;
        if (uploadStatusBadge) uploadStatusBadge.textContent = "Failed";
      } finally {
        uploadSubmitBtn.disabled = false;
        uploadSubmitBtn.innerHTML = `<i data-lucide="gamepad" class="w-4 h-4"></i><span>Create Quiz Game & Earn 30 Coins 🪙</span>`;
        if (window.lucide) window.lucide.createIcons();
      }
    });
  }

  // ==========================================
  // 🎮 LIVE QUIZ ARENA ENGINE
  // ==========================================
  const startGameBtn = document.getElementById("start-game-btn");
  const openPortalWindowBtn = document.getElementById("open-portal-window-btn");
  const playAgainBtn = document.getElementById("play-again-btn");
  const quizDifficultySelect = document.getElementById("quiz-difficulty-select");
  const gameArenaCard = document.getElementById("game-arena-card");
  const gamePlaceholderCard = document.getElementById("game-placeholder-card");
  const gamePodiumCard = document.getElementById("game-podium-card");

  // Arena HUD elements
  const arenaQuestionStep = document.getElementById("arena-question-step");
  const arenaTypeBadge = document.getElementById("arena-type-badge");
  const arenaStreakBadge = document.getElementById("arena-streak-badge");
  const arenaStreakCount = document.getElementById("arena-streak-count");
  const arenaTimerBar = document.getElementById("arena-timer-bar");
  const arenaTimerSeconds = document.getElementById("arena-timer-seconds");
  const arenaQuestionCoins = document.getElementById("arena-question-coins");
  const arenaQuestionInstruction = document.getElementById("arena-question-instruction");
  const arenaQuestionTitle = document.getElementById("arena-question-title");
  const arenaOptionsGrid = document.getElementById("arena-options-grid");

  // Power-up buttons
  const powerup5050 = document.getElementById("powerup-5050");
  const powerupFreeze = document.getElementById("powerup-freeze");
  const powerupDouble = document.getElementById("powerup-double");

  // Game state
  let gameState = {
    questions: [],
    currentIndex: 0,
    currentStreak: 0,
    maxStreak: 0,
    totalCoinsEarned: 0,
    userAnswers: {},
    timerInterval: null,
    timeLeft: 25,
    maxTime: 25,
    difficulty: "medium",
    questionType: "separated",
    powerupsUsed: { fiftyFifty: false, freeze: false, double: false },
    activeMultiplier: 1,
    isFrozen: false,
  };

  function openExamPortalWindow() {
    const difficulty = (quizDifficultySelect && quizDifficultySelect.value) || "medium";
    const subject = (uploadSubjectInput && uploadSubjectInput.value.trim()) || "General";
    const portalUrl = `/exam?difficulty=${encodeURIComponent(difficulty)}&subject=${encodeURIComponent(subject)}`;
    window.open(portalUrl, "_blank", "noopener");
  }

  if (startGameBtn) startGameBtn.addEventListener("click", startGame);
  if (openPortalWindowBtn) openPortalWindowBtn.addEventListener("click", openExamPortalWindow);
  if (playAgainBtn) playAgainBtn.addEventListener("click", startGame);

  async function startGame() {
    if (startGameBtn) {
      startGameBtn.disabled = true;
      startGameBtn.innerHTML = `<span class="animate-spin mr-1">◌</span> Loading Arena...`;
    }
    if (gamePlaceholderCard) gamePlaceholderCard.classList.add("hidden");
    if (gamePodiumCard) gamePodiumCard.classList.add("hidden");

    const selectedDifficulty = (quizDifficultySelect && quizDifficultySelect.value) || "medium";
    const selectedType = "separated";

    try {
      const resp = await fetch("/api/study/generate-quiz", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subject: (uploadSubjectInput && uploadSubjectInput.value.trim()) || "General Subject",
          difficulty: selectedDifficulty,
          question_type: selectedType,
        }),
      });

      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || "Unable to generate quiz from the uploaded material.");
      }
      const data = await resp.json();

      gameState.questions = data.questions;
      gameState.currentIndex = 0;
      gameState.currentStreak = 0;
      gameState.maxStreak = 0;
      gameState.totalCoinsEarned = 0;
      gameState.userAnswers = {};
      gameState.difficulty = data.difficulty || selectedDifficulty;
      gameState.questionType = data.question_type || selectedType;
      gameState.maxTime = data.time_per_question || 25;
      gameState.powerupsUsed = { fiftyFifty: false, freeze: false, double: false };

      resetPowerUpButtons();
      if (gameArenaCard) gameArenaCard.classList.remove("hidden");
      renderCurrentQuestion();
    } catch (err) {
      alert(err.message);
      if (gamePlaceholderCard) gamePlaceholderCard.classList.remove("hidden");
    } finally {
      if (startGameBtn) {
        startGameBtn.disabled = false;
        startGameBtn.innerHTML = `<i data-lucide="play" class="w-4 h-4 fill-white"></i><span>Start Live Game</span>`;
      }
      if (window.lucide) window.lucide.createIcons();
    }
  }

  function resetPowerUpButtons() {
    [powerup5050, powerupFreeze, powerupDouble].forEach((btn) => {
      if (btn) {
        btn.disabled = false;
        btn.classList.remove("opacity-40", "pointer-events-none");
      }
    });
  }

  function renderCurrentQuestion() {
    clearInterval(gameState.timerInterval);
    gameState.isFrozen = false;
    gameState.activeMultiplier = 1;
    gameState.timeLeft = gameState.maxTime || 25;

    const q = gameState.questions[gameState.currentIndex];
    const totalQ = gameState.questions.length;

    if (arenaQuestionStep) arenaQuestionStep.textContent = `Question ${gameState.currentIndex + 1} of ${totalQ}`;
    if (arenaTypeBadge) {
      if (q.type === "true_false") {
        arenaTypeBadge.textContent = "Section B • True / False";
        arenaTypeBadge.className = "px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-cyan-500/20 text-cyan-300 border border-cyan-500/40";
      } else {
        arenaTypeBadge.textContent = "Section A • Multiple Choice";
        arenaTypeBadge.className = "px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-indigo-500/20 text-indigo-300 border border-indigo-500/40";
      }
    }
    if (powerup5050) {
      powerup5050.classList.toggle("hidden", q.type === "true_false");
    }

    const rawQ = q.question || "";
    const splitIdx = rawQ.indexOf(': "');
    if (splitIdx !== -1 && splitIdx < 150) {
      const instr = rawQ.slice(0, splitIdx + 1).trim();
      let body = rawQ.slice(splitIdx + 2).trim();
      if (body.startsWith('"') && body.endsWith('"')) {
        body = body.slice(1, -1);
      }
      if (arenaQuestionInstruction) {
        arenaQuestionInstruction.textContent = instr;
        arenaQuestionInstruction.classList.remove("hidden");
      }
      if (arenaQuestionTitle) arenaQuestionTitle.textContent = body;
    } else {
      if (arenaQuestionInstruction) {
        arenaQuestionInstruction.textContent = q.type === "true_false" ? "True or False:" : "Answer the question below:";
        arenaQuestionInstruction.classList.remove("hidden");
      }
      if (arenaQuestionTitle) arenaQuestionTitle.textContent = rawQ;
    }

    // Update streak HUD
    if (arenaStreakBadge) {
      if (gameState.currentStreak > 1) {
        arenaStreakBadge.classList.remove("hidden");
        if (arenaStreakCount) arenaStreakCount.textContent = gameState.currentStreak;
      } else {
        arenaStreakBadge.classList.add("hidden");
      }
    }

    // Base reward calculation with streak multiplier
    const streakBonus = Math.min(gameState.currentStreak * 5, 20);
    if (arenaQuestionCoins) arenaQuestionCoins.textContent = `+${10 + streakBonus} 🪙`;

    // Render Options Buttons
    if (arenaOptionsGrid) {
      arenaOptionsGrid.innerHTML = "";
      q.options.forEach((optText, optIdx) => {
        const btn = document.createElement("button");
        btn.className = `quiz-option-btn quiz-opt-${optIdx % 4} w-full p-4 rounded-2xl border border-white/10 text-left transition flex items-center justify-between group`;
        btn.innerHTML = `
          <div class="flex items-center gap-3">
            <span class="w-8 h-8 rounded-xl bg-white/10 text-white font-bold flex items-center justify-center text-xs group-hover:scale-110 transition">
              ${String.fromCharCode(65 + optIdx)}
            </span>
            <span class="text-sm font-semibold text-slate-100">${optText}</span>
          </div>
        `;

        btn.addEventListener("click", () => handleAnswerSelected(optIdx, btn));
        arenaOptionsGrid.appendChild(btn);
      });
    }

    startTimer();
    if (window.lucide) window.lucide.createIcons();
  }

  function startTimer() {
    if (arenaTimerBar) arenaTimerBar.style.width = "100%";
    if (arenaTimerSeconds) arenaTimerSeconds.textContent = gameState.timeLeft;

    gameState.timerInterval = setInterval(() => {
      if (gameState.isFrozen) return;

      gameState.timeLeft -= 1;
      if (arenaTimerSeconds) arenaTimerSeconds.textContent = gameState.timeLeft;
      const pct = (gameState.timeLeft / gameState.maxTime) * 100;
      if (arenaTimerBar) arenaTimerBar.style.width = `${Math.max(pct, 0)}%`;

      if (gameState.timeLeft <= 0) {
        clearInterval(gameState.timerInterval);
        // Time ran out -> advance automatically
        handleAnswerSelected(-1, null);
      }
    }, 1000);
  }

  // Power-Ups Logic
  powerup5050.addEventListener("click", () => {
    if (gameState.powerupsUsed.fiftyFifty) return;
    gameState.powerupsUsed.fiftyFifty = true;
    powerup5050.disabled = true;
    powerup5050.classList.add("opacity-40", "pointer-events-none");

    const q = gameState.questions[gameState.currentIndex];
    const optionBtns = arenaOptionsGrid.querySelectorAll("button");
    let disabledCount = 0;
    optionBtns.forEach((btn, idx) => {
      if (disabledCount < 2 && idx !== q.correct_index) {
        btn.classList.add("opacity-20", "pointer-events-none");
        disabledCount++;
      }
    });
    rewards.showFloater("🎯 50:50 Used", "Removed 2 options");
  });

  powerupFreeze.addEventListener("click", () => {
    if (gameState.powerupsUsed.freeze) return;
    gameState.powerupsUsed.freeze = true;
    gameState.isFrozen = true;
    powerupFreeze.disabled = true;
    powerupFreeze.classList.add("opacity-40", "pointer-events-none");

    gameState.timeLeft += 15;
    arenaTimerSeconds.textContent = gameState.timeLeft;
    rewards.showFloater("⏳ Time Frozen", "+15s added");
  });

  powerupDouble.addEventListener("click", () => {
    if (gameState.powerupsUsed.double) return;
    gameState.powerupsUsed.double = true;
    gameState.activeMultiplier = 2;
    powerupDouble.disabled = true;
    powerupDouble.classList.add("opacity-40", "pointer-events-none");

    arenaQuestionCoins.textContent = `+${parseInt(arenaQuestionCoins.textContent.replace(/\D/g, "")) * 2} 🪙`;
    rewards.showFloater("⚡ 2x Coins", "Double reward active");
  });

  // When student answers
  function handleAnswerSelected(selectedIdx, clickedBtn) {
    clearInterval(gameState.timerInterval);
    const q = gameState.questions[gameState.currentIndex];
    gameState.userAnswers[q.id] = selectedIdx;

    // Disable all options
    const optionBtns = arenaOptionsGrid.querySelectorAll("button");
    optionBtns.forEach((b) => b.classList.add("pointer-events-none"));

    const isCorrect = (selectedIdx === q.correct_index);

    if (isCorrect) {
      if (clickedBtn) {
        clickedBtn.classList.add("selected-correct");
      }
      rewards.playDing();
      gameState.currentStreak += 1;
      gameState.maxStreak = Math.max(gameState.maxStreak, gameState.currentStreak);

      const earned = (10 + Math.min(gameState.currentStreak * 5, 25)) * gameState.activeMultiplier;
      gameState.totalCoinsEarned += earned;
      rewards.awardCoins(earned, `Streak x${gameState.currentStreak}! 🔥`);
    } else {
      if (clickedBtn) {
        clickedBtn.classList.add("selected-wrong");
      }
      // Instantly highlight the correct option in green so the user learns
      if (q.correct_index !== undefined && optionBtns[q.correct_index]) {
        optionBtns[q.correct_index].classList.add("selected-correct");
      }
      rewards.playBuzz();
      gameState.currentStreak = 0;
    }

    // Smooth transition: 900ms if correct, 1500ms if wrong so student can see the red light & explanation
    setTimeout(() => {
      gameState.currentIndex += 1;
      if (gameState.currentIndex < gameState.questions.length) {
        renderCurrentQuestion();
      } else {
        finishGame();
      }
    }, isCorrect ? 900 : 1500);
  }

  // Post-Game Victory Screen
  async function finishGame() {
    gameArenaCard.classList.add("hidden");
    gamePodiumCard.classList.remove("hidden");
    rewards.playFanfare();

    try {
      const resp = await fetch("/api/study/grade-quiz", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answers: gameState.userAnswers }),
      });
      const result = await resp.json();

      const pAcc = document.getElementById("podium-accuracy");
      const pScore = document.getElementById("podium-score");
      const pCoins = document.getElementById("podium-coins");
      const pStreak = document.getElementById("podium-streak");
      if (pAcc) pAcc.textContent = `${result.percentage}%`;
      if (pScore) pScore.textContent = `${result.score}/${result.total_questions}`;
      if (pCoins) pCoins.textContent = `+${gameState.totalCoinsEarned} 🪙`;
      if (pStreak) pStreak.textContent = `${gameState.maxStreak}x 🔥`;

      const gapsList = document.getElementById("podium-gaps-list");
      gapsList.innerHTML = "";
      if (result.revision_pointers && result.revision_pointers.length > 0) {
        result.revision_pointers.forEach((p) => {
          const item = document.createElement("div");
          item.className = "flex items-start gap-1.5 text-xs text-amber-200/90";
          item.innerHTML = `<span class="text-amber-400 font-bold">•</span><span>${p}</span>`;
          gapsList.appendChild(item);
        });
      } else {
        gapsList.innerHTML = `<div class="text-emerald-400 font-semibold">Flawless performance! Zero knowledge gaps found.</div>`;
      }
    } catch (e) {
      console.error(e);
    }

    if (window.lucide) window.lucide.createIcons();
  }

  // ==========================================
  // 🗂️ CONCEPT FLASHCARDS
  // ==========================================
  const flashcardsGrid = document.getElementById("flashcards-grid");
  const loadCardsBtn = document.getElementById("load-cards-btn");
  if (loadCardsBtn) loadCardsBtn.addEventListener("click", loadFlashcards);

  async function loadFlashcards() {
    flashcardsGrid.innerHTML = `<div class="col-span-full p-6 text-center text-slate-400 text-xs">Extracting concept flashcards...</div>`;
    try {
      const resp = await fetch("/api/study/flashcards");
      const cards = await resp.json();
      flashcardsGrid.innerHTML = "";

      if (!cards || cards.length === 0) {
        flashcardsGrid.innerHTML = `<div class="col-span-full p-6 text-center text-slate-500 text-xs">Upload notes to extract flashcards.</div>`;
        return;
      }

      cards.forEach((card) => {
        const cardEl = document.createElement("div");
        cardEl.className = "glass-card rounded-2xl p-5 border border-white/10 hover:border-cyan-500/50 cursor-pointer transition min-h-[160px] flex flex-col justify-between";
        cardEl.innerHTML = `
          <div class="flex items-center justify-between text-[10px] text-cyan-400 font-bold uppercase tracking-wider">
            <span>Concept</span>
            <span class="text-slate-500">Click to Flip (+5 🪙)</span>
          </div>
          <div class="card-front py-3">
            <h4 class="text-sm font-bold text-white">${card.term}</h4>
            <p class="text-xs text-slate-400 mt-1 line-clamp-2">${card.key_takeaway}</p>
          </div>
          <div class="card-back hidden py-3 text-xs text-slate-200">
            <p class="leading-relaxed">${card.definition}</p>
            <div class="mt-2 text-[10px] text-slate-500 font-mono">${card.source_citation}</div>
          </div>
          <div class="text-[10px] text-slate-500 border-t border-white/5 pt-2 flex items-center justify-between">
            <span>Grounded Card</span>
            <i data-lucide="repeat" class="w-3 h-3 text-cyan-400"></i>
          </div>
        `;

        cardEl.addEventListener("click", () => {
          const front = cardEl.querySelector(".card-front");
          const back = cardEl.querySelector(".card-back");
          front.classList.toggle("hidden");
          back.classList.toggle("hidden");

          if (!rewards.flippedCards.has(card.id)) {
            rewards.flippedCards.add(card.id);
            rewards.awardCoins(5, "Studied Flashcard! 💡");
          }
        });

        flashcardsGrid.appendChild(cardEl);
      });
      if (window.lucide) window.lucide.createIcons();
    } catch (err) {
      flashcardsGrid.innerHTML = `<div class="col-span-full p-4 text-center text-rose-400 text-xs">Error: ${err.message}</div>`;
    }
  }

  // ==========================================
  // 💬 GROUNDED AI TUTOR & RAG ENGINE CONFIG
  // ==========================================
  const openAiModalBtn = document.getElementById("open-ai-modal-btn");
  const closeAiModalBtn = document.getElementById("close-ai-modal-btn");
  const aiConfigModal = document.getElementById("ai-config-modal");
  const aiEngineBadge = document.getElementById("ai-engine-badge");
  const aiProviderSelect = document.getElementById("ai-provider-select");
  const aiKeyGroup = document.getElementById("ai-key-group");
  const aiApiKeyInput = document.getElementById("ai-api-key-input");
  const aiModelInput = document.getElementById("ai-model-input");
  const aiBaseurlGroup = document.getElementById("ai-baseurl-group");
  const aiBaseurlInput = document.getElementById("ai-baseurl-input");
  const aiConfigStatus = document.getElementById("ai-config-status");
  const saveAiConfigBtn = document.getElementById("save-ai-config-btn");

  const defaultModels = {
    mock: "grounded-local-v2",
    llama: "Llama-4-Scout-17B-16E-Instruct-FP8",
    gemini: "gemini-2.5-flash",
    openai: "gpt-4o-mini",
    ollama: "llama3.2",
  };

  function updateProviderFields() {
    if (!aiProviderSelect) return;
    const prov = aiProviderSelect.value;
    if (aiKeyGroup) aiKeyGroup.classList.toggle("hidden", prov === "mock" || prov === "ollama");
    if (aiBaseurlGroup) aiBaseurlGroup.classList.toggle("hidden", prov !== "ollama" && prov !== "llama");
    if (aiBaseurlInput) {
      if (prov === "llama" && !aiBaseurlInput.value) aiBaseurlInput.value = "https://api.llama.com/compat/v1";
      else if (prov === "ollama" && aiBaseurlInput.value.includes("api.llama.com")) aiBaseurlInput.value = "http://127.0.0.1:11434";
    }
    if (aiModelInput) aiModelInput.value = defaultModels[prov] || "";
  }

  function updateAiBadge(provider, active) {
    if (!aiEngineBadge) return;
    const labels = {
      mock: "AI: Local RAG",
      llama: active ? "AI: Llama Live" : "AI: Llama (No Key)",
      gemini: active ? "AI: Gemini Live" : "AI: Gemini (No Key)",
      openai: active ? "AI: OpenAI Live" : "AI: OpenAI (No Key)",
      ollama: "AI: Ollama Local",
    };
    aiEngineBadge.textContent = labels[provider] || "AI: Local RAG";
  }

  async function loadAIConfig() {
    try {
      const resp = await fetch("/api/ai/config");
      if (!resp.ok) return;
      const cfg = await resp.json();
      if (aiProviderSelect) aiProviderSelect.value = cfg.provider || "mock";
      updateProviderFields();
      if (aiModelInput && cfg.model_name) aiModelInput.value = cfg.model_name;
      if (aiBaseurlInput && cfg.base_url) aiBaseurlInput.value = cfg.base_url;
      updateAiBadge(cfg.provider, cfg.llm_active);
    } catch (e) {
      // Offline fallback
    }
  }

  if (openAiModalBtn && aiConfigModal) {
    openAiModalBtn.addEventListener("click", () => {
      aiConfigModal.classList.remove("hidden");
      if (aiConfigStatus) aiConfigStatus.classList.add("hidden");
    });
  }
  if (closeAiModalBtn && aiConfigModal) {
    closeAiModalBtn.addEventListener("click", () => aiConfigModal.classList.add("hidden"));
  }
  if (aiProviderSelect) {
    aiProviderSelect.addEventListener("change", updateProviderFields);
  }
  if (saveAiConfigBtn) {
    saveAiConfigBtn.addEventListener("click", async () => {
      saveAiConfigBtn.disabled = true;
      saveAiConfigBtn.innerHTML = `<span class="animate-spin mr-1">◌</span> Testing AI Connection...`;
      try {
        const resp = await fetch("/api/ai/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider: aiProviderSelect ? aiProviderSelect.value : "mock",
            api_key: aiApiKeyInput ? aiApiKeyInput.value.trim() || null : null,
            model_name: aiModelInput ? aiModelInput.value.trim() || null : null,
            base_url: aiBaseurlInput ? aiBaseurlInput.value.trim() || null : null,
            test_connection: true,
          }),
        });
        const res = await resp.json();
        updateAiBadge(res.provider, res.llm_active);
        if (aiConfigStatus) {
          aiConfigStatus.className = res.ok
            ? "p-2.5 rounded-xl text-[11px] font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
            : "p-2.5 rounded-xl text-[11px] font-medium bg-rose-500/15 text-rose-300 border border-rose-500/30";
          aiConfigStatus.textContent = res.message || (res.ok ? "Connected!" : "Connection failed.");
          aiConfigStatus.classList.remove("hidden");
        }
      } catch (err) {
        if (aiConfigStatus) {
          aiConfigStatus.className = "p-2.5 rounded-xl text-[11px] font-medium bg-rose-500/15 text-rose-300 border border-rose-500/30";
          aiConfigStatus.textContent = `Error: ${err.message}`;
          aiConfigStatus.classList.remove("hidden");
        }
      } finally {
        saveAiConfigBtn.disabled = false;
        saveAiConfigBtn.innerHTML = `<i data-lucide="zap" class="w-4 h-4"></i><span>Save & Test AI Connection</span>`;
        if (window.lucide) window.lucide.createIcons();
      }
    });
  }
  loadAIConfig();

  // ==========================================
  // 📋 REVISION SUMMARY
  // ==========================================
  const studyGuideContent = document.getElementById("study-guide-content");
  const loadGuideBtn = document.getElementById("load-guide-btn");
  if (loadGuideBtn) loadGuideBtn.addEventListener("click", loadStudyGuide);

  async function loadStudyGuide() {
    studyGuideContent.innerHTML = `<div class="p-6 text-center text-slate-400 text-xs">Generating study summary...</div>`;
    try {
      const resp = await fetch("/api/study/summary");
      const data = await resp.json();
      studyGuideContent.innerHTML = "";

      const conceptBox = document.createElement("div");
      conceptBox.className = "space-y-3";
      conceptBox.innerHTML = `<h4 class="text-xs font-bold text-slate-300 uppercase tracking-wider">Core Material Synthesized:</h4>`;

      const list = document.createElement("div");
      list.className = "grid grid-cols-1 md:grid-cols-2 gap-3";
      (data.key_concepts || []).forEach((c) => {
        const item = document.createElement("div");
        item.className = "p-3.5 rounded-xl bg-slate-900/60 border border-white/10 text-xs space-y-1";
        item.innerHTML = `
          <div class="font-bold text-white">${c.concept}</div>
          <div class="text-slate-400 text-[11px] leading-relaxed">${c.summary}</div>
          <div class="text-[10px] text-slate-500 font-mono pt-1">Source: ${c.citation}</div>
        `;
        list.appendChild(item);
      });
      conceptBox.appendChild(list);
      studyGuideContent.appendChild(conceptBox);

      const tipsBox = document.createElement("div");
      tipsBox.className = "p-4 rounded-xl bg-purple-500/10 border border-purple-500/20 space-y-2 mt-4";
      tipsBox.innerHTML = `<h4 class="text-xs font-bold text-purple-300">Exam Preparation Tips:</h4>`;
      (data.exam_tips || []).forEach((tip) => {
        const tipEl = document.createElement("div");
        tipEl.className = "text-xs text-slate-300 flex items-center gap-2";
        tipEl.innerHTML = `<span class="text-purple-400 font-bold">✓</span><span>${tip}</span>`;
        tipsBox.appendChild(tipEl);
      });
      studyGuideContent.appendChild(tipsBox);

      if (window.lucide) window.lucide.createIcons();
    } catch (err) {
      studyGuideContent.innerHTML = `<div class="p-4 text-center text-rose-400 text-xs">Error: ${err.message}</div>`;
    }
  }
});
