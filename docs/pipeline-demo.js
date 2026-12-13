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
    eventLog: document.getElementById('sseEventLog')
  };

  let simRunId = 0;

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
    window.dispatchEvent(new CustomEvent('noema:demo-stage', { detail: ev }));
  }

  async function runLocalDemoSimulation() {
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

    window.dispatchEvent(new CustomEvent('noema:demo-run', { detail: true }));
    for (let i = 0; i < stages.length; i++) {
      await new Promise(r => setTimeout(r, i === 0 ? 60 : 980));
      if (currentRun !== simRunId) return;
      applyConnectomeEvent(stages[i]);
    }
    window.dispatchEvent(new CustomEvent('noema:demo-run', { detail: false }));
    LIVE_DOM.status.textContent = 'DEMO DONE';
    LIVE_DOM.status.className = 'text-[#94A3B8]';
  }

  document.getElementById('btnStartWalkthrough').addEventListener('click', () => {
    setInspector(true);
    LIVE_DOM.btnRun.focus({ preventScroll: true });
    runLocalDemoSimulation();
  });
  LIVE_DOM.btnRun.addEventListener('click', runLocalDemoSimulation);
  LIVE_DOM.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') runLocalDemoSimulation(); });
})();
