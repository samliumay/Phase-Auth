/* Moves the player of the "Demo call" tab with its sound. Loaded once in the page head. */
(() => {
  const TEXT = {
    WARMING_UP: ["", "Listening. The first verdict needs 5 seconds"],
    VERIFIED: ["ok", "Verified: this is really Caller B"],
    REJECTED: ["no", "Do not trust this voice"],
    UNVERIFIED: ["", "Silent for too long, checking again"],
  };
  let current = null;
  function show(p, audio) {
    const call = JSON.parse(p.dataset.call), cells = p.querySelectorAll(".pa-cells i"), n = cells.length;
    const t = Math.min(audio.currentTime, n), done = audio.ended ? n : Math.floor(t);
    cells.forEach((c, i) => c.classList.toggle("on", i < done));
    p.querySelector(".pa-head").style.left = 100 * (audio.ended ? 1 : t / n) + "%";
    const cut = p.querySelector(".pa-cut");
    if (cut) cut.classList.toggle("on", audio.ended || t >= call.hijack);
    const now = p.querySelector(".pa-now"), [cls, text] = TEXT[done ? call.states[done - 1] : "WARMING_UP"];
    now.className = "pa-now " + cls;
    now.textContent = text;
    p.querySelector(".pa-play").textContent = audio.ended ? "Play again" : audio.paused ? "Play" : "Pause";
  }
  function start(p) {
    const audio = p.querySelector("audio");
    if (current && current !== audio) current.pause();
    current = audio;
    const tick = () => { if (!p.isConnected) return audio.pause(); show(p, audio); if (!audio.paused) requestAnimationFrame(tick); };
    audio.onpause = audio.onended = () => show(p, audio);
    audio.play().then(tick, () => {});
  }
  document.addEventListener("click", e => {
    const b = e.target.closest && e.target.closest(".pa-play");
    if (!b) return;
    const p = b.closest(".pa-player"), audio = p.querySelector("audio");
    if (audio.paused) start(p); else audio.pause();
  });
  new MutationObserver(() => {
    if (current && !current.isConnected) { current.pause(); current = null; }
    for (const p of document.querySelectorAll('.pa-player[data-autoplay="1"]')) { p.dataset.autoplay = "0"; start(p); }
  }).observe(document.documentElement, {childList: true, subtree: true});
})();
