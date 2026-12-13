// The text walkthrough and mobile inspector work independently of the optional 3D scene.
(() => {
  const inspectorToggle = document.getElementById('btnToggleInspector');
  const inspectorDock = document.getElementById('inspectorDock');
  function setInspector(open) {
    inspectorDock.classList.toggle('mobile-open', open);
    inspectorToggle.classList.toggle('active', open);
    inspectorToggle.setAttribute('aria-expanded', String(open));
  }
  inspectorToggle.addEventListener('click', () => {
    setInspector(!inspectorDock.classList.contains('mobile-open'));
  });
  inspectorDock.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && inspectorDock.classList.contains('mobile-open')) {
      setInspector(false);
      const target = inspectorToggle.offsetParent ? inspectorToggle : document.getElementById('btnStartWalkthrough');
      target.focus();
    }
  });

  const LIVE_DOM = {
    btnRun: document.getElementById('btnRunLiveThink'),
    input: document.getElementById('liveTaskInput'),
    status: document.getElementById('sseStatusBadge'),
    routerArm: document.getElementById('mlRouterArm'),
    mksScore: document.getElementById('mlMksScore'),
    mctsInfo: document.getElementById('mlMctsInfo'),
    judgeCalib: document.getElementById('mlJudgeCalib'),
    eventLog: document.getElementById('sseEventLog'),
    z3Badge: document.getElementById('z3Badge'),
    z3Details: document.getElementById('z3CounterexampleBox')
  };

  let simRunId = 0;
  let running = false;

  function setRunning(value) {
    running = value;
    LIVE_DOM.btnRun.textContent = value ? 'СТОП' : 'ПУСК';
    LIVE_DOM.btnRun.setAttribute('aria-pressed', String(value));
    LIVE_DOM.btnRun.setAttribute('aria-label', value ? 'Остановить демонстрацию' : 'Запустить демонстрацию пайплайна');
    window.dispatchEvent(new CustomEvent('noema:demo-run', { detail: value }));
  }

  function stopSimulation() {
    if (!running) return;
    ++simRunId;
    setRunning(false);
    LIVE_DOM.status.textContent = 'ОСТАНОВЛЕНО';
    LIVE_DOM.status.className = 'text-[#94A3B8]';
    LIVE_DOM.eventLog.textContent = 'Демонстрация остановлена. Можно запустить снова.';
  }

  function applyConnectomeEvent(ev) {
    if (!ev || typeof ev !== 'object') return;
    if (ev.router_arm) LIVE_DOM.routerArm.textContent = ev.router_arm;
    if (ev.mks_label) {
      LIVE_DOM.mksScore.textContent = ev.mks_label;
      LIVE_DOM.mksScore.className = ev.mks_ok ? 'text-[#34D399] font-semibold' : 'text-[#FB7185] font-semibold';
    }
    if (ev.mcts_summary) LIVE_DOM.mctsInfo.textContent = ev.mcts_summary;
    if (ev.judge_summary) LIVE_DOM.judgeCalib.textContent = ev.judge_summary;
    if (ev.message) LIVE_DOM.eventLog.textContent = ev.message;
    // Keep the proof summary useful even when WebGL never initializes.
    if (ev.z3_status) {
      const sat = ev.z3_status === 'SAT';
      LIVE_DOM.z3Badge.textContent = 'DEMO · ' + ev.z3_status;
      LIVE_DOM.z3Badge.className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold ' +
        (sat ? 'bg-[#34D399]/15 text-[#34D399]' : 'bg-[#FB7185]/20 text-[#FDA4AF]');
      LIVE_DOM.z3Details.className = 'mt-2 pt-1.5 border-t border-[#94A3B8]/15 text-[9.5px] leading-relaxed whitespace-pre-wrap ' +
        (sat ? 'text-[#34D399]' : 'text-[#FDA4AF]');
      LIVE_DOM.z3Details.textContent = sat ? ev.proof_note : 'Демо: ' + ev.unsat_core;
    }
    window.dispatchEvent(new CustomEvent('noema:demo-stage', { detail: ev }));
  }

  async function runLocalDemoSimulation() {
    if (running) stopSimulation();
    const currentRun = ++simRunId;
    const taskTitle = LIVE_DOM.input.value.trim() || 'FastAPI service';
    for (const field of [LIVE_DOM.routerArm, LIVE_DOM.mksScore, LIVE_DOM.mctsInfo, LIVE_DOM.judgeCalib]) {
      field.textContent = '—';
      field.className = 'text-[#94A3B8] font-semibold';
    }
    LIVE_DOM.eventLog.textContent = 'Starting offline simulation…';
    LIVE_DOM.status.textContent = 'DEMO SIM';
    LIVE_DOM.status.className = 'text-[#38BDF8]';

    const stages = [
      { cluster: 1, router_arm: 'sim: local-7b', message: `[DEMO N-01] Simulated route for "${taskTitle.slice(0, 24)}..."` },
      { cluster: 2, message: '[DEMO N-02] Simulated bi-temporal RRF memory lookup' },
      { cluster: 3, mcts_summary: 'sim: DAG expand', message: '[DEMO N-03] Simulated ChainOfThought DAG synthesis' },
      { cluster: 4, z3_status: 'UNSAT', mks_label: 'sim: weak', mks_ok: false, unsat_core: 'sim: divisor=0 counterexample -> refine', message: '[DEMO N-04] Simulated Z3 UNSAT block -> refining patch' },
      { cluster: 4, z3_status: 'SAT', mks_label: 'sim: pass', mks_ok: true, mcts_summary: 'sim: 1 refine', proof_note: 'Demo Simulation: SAT (not live Z3)\nRun pytest / noema CLI for real verification.', message: '[DEMO N-04] Simulated Z3 SAT after refine loop' },
      { cluster: 5, judge_summary: 'sim: calibrated', message: '[DEMO N-05] Walkthrough complete (offline browser sim)' }
    ];

    setRunning(true);
    for (let i = 0; i < stages.length; i++) {
      await new Promise(r => setTimeout(r, i === 0 ? 60 : 980));
      if (currentRun !== simRunId) return;
      applyConnectomeEvent(stages[i]);
    }
    setRunning(false);
    LIVE_DOM.status.textContent = 'DEMO DONE';
    LIVE_DOM.status.className = 'text-[#94A3B8]';
  }

  document.getElementById('btnStartWalkthrough').addEventListener('click', () => {
    setInspector(true);
    LIVE_DOM.btnRun.focus({ preventScroll: true });
    runLocalDemoSimulation();
  });
  LIVE_DOM.btnRun.addEventListener('click', () => {
    if (running) stopSimulation();
    else runLocalDemoSimulation();
  });
  LIVE_DOM.input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing) runLocalDemoSimulation();
  });
})();
