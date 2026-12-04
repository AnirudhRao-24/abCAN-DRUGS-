import React, { useState } from 'react';
import { Cpu } from 'lucide-react';

const MODES = [
  { id: 'all', label: 'Full System' },
  { id: 'live', label: 'Live Prediction Flow' },
  { id: 'model', label: 'AI Model Internals' },
  { id: 'offline', label: 'Training & CI' },
];

const DEFAULT_INFO = 'Click any component block to inspect its role and file path.';

const NODES = [
  {
    id: 'ui',
    tags: ['all', 'live'],
    x: 18,
    y: 42,
    w: 138,
    h: 68,
    color: 'var(--apple-blue)',
    title: '3D Web App',
    sub1: 'React + 3Dmol.js',
    sub2: 'frontend/src/App.jsx',
    info: 'React 19 + 3Dmol.js workbench (frontend/src/App.jsx): click 3D residues, run 4 optimization workflows, and export CSV/FASTA/PyMOL.',
  },
  {
    id: 'cli',
    tags: ['all', 'live'],
    x: 18,
    y: 122,
    w: 138,
    h: 64,
    color: 'var(--apple-blue)',
    title: 'CLI Tools',
    sub1: 'predict.py',
    sub2: 'optimize.py',
    info: 'Command-line tools (predict.py, optimize.py): run single/multi ddG predictions, saturation scans, and alanine hotspot scans.',
  },
  {
    id: 'bat',
    tags: ['all', 'live'],
    x: 18,
    y: 198,
    w: 138,
    h: 62,
    color: 'var(--apple-blue)',
    title: 'Launcher',
    sub1: 'start_abCAN.bat',
    sub2: null,
    info: 'Windows one-click launcher (start_abCAN.bat): starts FastAPI (:8000), Vite dev server (:5173), and opens the dashboard.',
  },
  {
    id: 'api',
    tags: ['all', 'live'],
    x: 194,
    y: 42,
    w: 158,
    h: 86,
    color: '#0891b2',
    title: 'FastAPI Server',
    sub1: 'REST API + Static UI',
    sub2: 'server.py (:8000)',
    sub3: 'LRU Cache & Workers',
    info: 'FastAPI backend (server.py): validates PDBs, caches up to 32 complexes (PROTEINS_OBJ_CACHE), manages async screen jobs, and serves frontend/dist.',
  },
  {
    id: 'files',
    tags: ['all', 'live', 'offline'],
    x: 194,
    y: 142,
    w: 158,
    h: 58,
    color: '#0891b2',
    title: 'Local Files',
    sub1: 'data/  uploads/  results/',
    sub2: null,
    info: 'Local storage: runtime staged PDBs (uploads/), 340+ complex library & splits (data/), and saved benchmark metrics (results/).',
  },
  {
    id: 'rcsb',
    tags: ['all', 'live', 'offline'],
    x: 194,
    y: 210,
    w: 158,
    h: 50,
    color: '#0891b2',
    dashed: true,
    title: 'RCSB PDB',
    sub1: 'files.rcsb.org',
    sub2: null,
    info: 'External RCSB Protein Data Bank (files.rcsb.org): one-click 4-character PDB structure downloads via POST /fetch-pdb.',
  },
  {
    id: 'parse',
    tags: ['all', 'live', 'model'],
    x: 392,
    y: 42,
    w: 254,
    h: 60,
    badge: 'A',
    color: 'var(--apple-indigo)',
    title: 'Parse PDB & 5 A Interface',
    sub1: 'scripts/process_input.py',
    sub2: null,
    info: 'Step A (scripts/process_input.py): extracts N/CA/C/O backbone coordinates, detects 5.0 A paratope-epitope interface, and validates mutations.',
  },
  {
    id: 'opt',
    tags: ['all', 'live'],
    x: 392,
    y: 118,
    w: 254,
    h: 64,
    badge: 'B',
    color: 'var(--apple-indigo)',
    title: 'Scan + Safety & Uncertainty',
    sub1: 'optimize.py + developability.py',
    sub2: null,
    info: 'Step B (optimize.py + scripts/developability.py): runs batched saturation/combo/alanine scans, MC-Dropout uncertainty, and sequence/steric risk checks.',
  },
  {
    id: 'gnn',
    tags: ['all', 'live', 'model'],
    x: 392,
    y: 198,
    w: 254,
    h: 64,
    badge: 'C',
    color: 'var(--apple-indigo)',
    strong: true,
    title: 'Decoder GNN -> ddG (kcal/mol)',
    sub1: 'Geometry + MPNN + Antisymmetry',
    sub2: 'scripts/model.py',
    info: 'Step C (scripts/model.py - Decoder): coarse-grains flanks (block_size=32), encodes 3D dihedrals/RBF/orientations, runs MPNN + dual attention & antisymmetric readout.',
  },
  {
    id: 'ckpt',
    tags: ['all', 'live', 'model', 'offline'],
    x: 684,
    y: 42,
    w: 198,
    h: 72,
    color: 'var(--apple-green)',
    title: 'Model Checkpoint',
    sub1: '2.59M params (L_max 800)',
    sub2: 'ckpt/pre-trained_model.pt',
    info: 'Consolidated model weights (ckpt/pre-trained_model.pt): 2.59M parameters, L_max=800, calibrated uncertainty_scale=22.2229.',
  },
  {
    id: 'tests',
    tags: ['all', 'offline'],
    x: 684,
    y: 128,
    w: 198,
    h: 60,
    color: 'var(--apple-green)',
    title: 'Test Suite',
    sub1: 'tests/test_abcan.py (14)',
    sub2: null,
    info: 'Automated test suite (tests/test_abcan.py): 14 tests verifying PDB parsing, exact antisymmetry, developability checks, and FastAPI endpoints.',
  },
  {
    id: 'ci',
    tags: ['all', 'offline'],
    x: 684,
    y: 200,
    w: 198,
    h: 60,
    color: 'var(--apple-green)',
    title: 'CI/CD & Docker',
    sub1: 'ci.yml + Dockerfile',
    sub2: null,
    info: 'CI & Production Container (.github/workflows/ci.yml + Dockerfile): runs oxlint, Vite build, Python unittest, and multi-stage Docker image.',
  },
  {
    id: 'prep',
    tags: ['all', 'offline'],
    x: 20,
    y: 322,
    w: 198,
    h: 50,
    color: 'var(--apple-orange)',
    title: '1. Curate Datasets',
    sub1: 'prepare_datasets.py',
    sub2: null,
    info: 'Curates SKEMPI 2.0 + AB-Bind into zero-PDB-overlap train/val/test splits (scripts/prepare_datasets.py).',
  },
  {
    id: 'esm',
    tags: ['all', 'offline'],
    x: 244,
    y: 322,
    w: 174,
    h: 50,
    color: 'var(--apple-orange)',
    dashed: true,
    title: '2. ESM Cache (Opt.)',
    sub1: 'cache_esm.py',
    sub2: null,
    info: 'Optional offline ESM-2 embedding extractor (scripts/cache_esm.py) for training within 4 GB VRAM.',
  },
  {
    id: 'train',
    tags: ['all', 'offline'],
    x: 444,
    y: 322,
    w: 198,
    h: 50,
    color: 'var(--apple-orange)',
    title: '3. Train & Calibrate',
    sub1: 'scripts/train.py',
    sub2: null,
    info: 'VRAM-budgeted fine-tuning with SmoothL1 + PCC loss and val.csv MC-Dropout uncertainty calibration (scripts/train.py).',
  },
  {
    id: 'eval',
    tags: ['all', 'offline'],
    x: 668,
    y: 322,
    w: 214,
    h: 50,
    color: 'var(--apple-orange)',
    title: '4. Benchmark Eval',
    sub1: 'evaluate_pretrained.py',
    sub2: null,
    info: 'Evaluates checkpoints across M305, unseen antibody holdout, and general test splits (scripts/evaluate_pretrained.py).',
  },
];

const ZONES = [
  { x: 8, y: 8, w: 158, h: 266, color: 'var(--apple-blue)', label: '1. USER ENTRY', tags: ['all', 'live'] },
  { x: 184, y: 8, w: 178, h: 266, color: '#0891b2', label: '2. API & DATA', tags: ['all', 'live'] },
  { x: 380, y: 8, w: 276, h: 266, color: 'var(--apple-indigo)', label: '3. AI PREDICTION PIPELINE', tags: ['all', 'live', 'model'] },
  { x: 674, y: 8, w: 218, h: 266, color: 'var(--apple-green)', label: '4. WEIGHTS & OPS', tags: ['all', 'live', 'model', 'offline'] },
  { x: 8, y: 290, w: 884, h: 92, color: 'var(--apple-orange)', label: '5. OFFLINE TRAINING & BENCHMARK PIPELINE', tags: ['all', 'offline'] },
];

const EDGES = [
  { d: 'M 156 76 L 194 76', color: 'var(--apple-blue)', marker: 'url(#arch-arr-blue)', tags: ['all', 'live'] },
  { d: 'M 87 198 L 87 184 L 14 184 L 14 76 L 18 76', color: 'var(--apple-blue)', marker: 'url(#arch-arr-blue)', dashed: true, tags: ['all', 'live'] },
  { d: 'M 156 156 L 172 156 L 172 282 L 372 282 L 372 72 L 390 72', color: 'var(--apple-blue)', marker: 'url(#arch-arr-blue)', tags: ['all', 'live'] },
  { d: 'M 273 128 L 273 142', color: '#0891b2', markerStart: 'url(#arch-arr-teal)', marker: 'url(#arch-arr-teal)', tags: ['all', 'live'] },
  { d: 'M 352 106 L 366 106 L 366 236 L 354 236', color: '#0891b2', markerStart: 'url(#arch-arr-teal)', marker: 'url(#arch-arr-teal)', dashed: true, tags: ['all', 'live'] },
  { d: 'M 352 72 L 390 72', color: '#0891b2', marker: 'url(#arch-arr-teal)', tags: ['all', 'live'] },
  { d: 'M 518 102 L 518 118', color: 'var(--apple-indigo)', marker: 'url(#arch-arr-indigo)', tags: ['all', 'live', 'model'] },
  { d: 'M 518 182 L 518 198', color: 'var(--apple-indigo)', marker: 'url(#arch-arr-indigo)', tags: ['all', 'live', 'model'] },
  { d: 'M 684 78 L 664 78 L 664 232 L 648 232', color: 'var(--apple-green)', marker: 'url(#arch-arr-green)', tags: ['all', 'live', 'model'] },
  { d: 'M 218 348 L 242 348', color: 'var(--apple-orange)', marker: 'url(#arch-arr-orange)', tags: ['all', 'offline'] },
  { d: 'M 418 348 L 442 348', color: 'var(--apple-orange)', marker: 'url(#arch-arr-orange)', tags: ['all', 'offline'] },
  { d: 'M 642 348 L 666 348', color: 'var(--apple-orange)', marker: 'url(#arch-arr-orange)', tags: ['all', 'offline'] },
  { d: 'M 542 322 L 542 282 L 664 282 L 664 78 L 682 78', color: 'var(--apple-orange)', marker: 'url(#arch-arr-orange)', dashed: true, tags: ['all', 'offline'] },
  { d: 'M 774 322 L 774 282 L 273 282 L 273 202', color: 'var(--apple-orange)', marker: 'url(#arch-arr-orange)', dashed: true, tags: ['all', 'offline'] },
];

export default function ArchitectureDiagram() {
  const [mode, setMode] = useState('all');
  const [selectedId, setSelectedId] = useState(null);

  const selectedNode = NODES.find((n) => n.id === selectedId);

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setSelectedId(null);
  };

  return (
    <section className="docs-card arch-card">
      <div className="arch-header">
        <div>
          <h2 style={{ marginBottom: '0.2rem' }}>
            <Cpu size={17} color="#0ea5e9" /> System &amp; Model Architecture
          </h2>
          <p className="arch-subtitle">
            Visual blueprint of how the 3D workbench, FastAPI backend, geometric neural network, and training pipeline fit together.
          </p>
        </div>

        <div className="arch-mode-group" role="tablist" aria-label="Architecture layer filter">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={mode === m.id}
              className={`arch-mode-btn ${mode === m.id ? 'active' : ''}`}
              onClick={() => handleModeChange(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <div className="arch-svg-wrap">
        <svg viewBox="0 0 900 390" className="arch-svg" role="img" aria-label="abCAN-DRUGS interactive system architecture diagram">
          <defs>
            <marker id="arch-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--apple-blue)" />
            </marker>
            <marker id="arch-arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#0891b2" />
            </marker>
            <marker id="arch-arr-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--apple-indigo)" />
            </marker>
            <marker id="arch-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--apple-green)" />
            </marker>
            <marker id="arch-arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--apple-orange)" />
            </marker>
          </defs>

          {ZONES.map((z) => {
            const active = mode === 'all' || z.tags.includes(mode);
            return (
              <g key={z.label} className={`arch-fade ${active ? '' : 'dimmed'}`}>
                <rect
                  x={z.x}
                  y={z.y}
                  width={z.w}
                  height={z.h}
                  rx="12"
                  fill={z.color}
                  fillOpacity="0.06"
                  stroke={z.color}
                  strokeOpacity="0.32"
                  strokeWidth="1.2"
                />
                <text x={z.x + 12} y={z.y + 20} fontSize="12" fontWeight="700" fill={z.color}>
                  {z.label}
                </text>
              </g>
            );
          })}

          {EDGES.map((e, idx) => {
            const active = mode === 'all' || e.tags.includes(mode);
            const animate = mode !== 'all' && e.tags.includes(mode);
            return (
              <path
                key={idx}
                d={e.d}
                fill="none"
                stroke={e.color}
                strokeWidth="1.9"
                strokeDasharray={animate ? '6 4' : e.dashed ? '4 3' : undefined}
                markerStart={e.markerStart}
                markerEnd={e.marker}
                className={`arch-fade ${active ? '' : 'dimmed'} ${animate ? 'arch-flow-active' : ''}`}
              />
            );
          })}

          {NODES.map((n) => {
            const active = mode === 'all' || n.tags.includes(mode);
            const isSelected = selectedId === n.id;
            const titleX = n.badge ? n.x + 36 : n.x + 12;
            const titleY = n.badge ? n.y + 23 : n.y + 22;

            return (
              <g
                key={n.id}
                className={`arch-node arch-fade ${active ? '' : 'dimmed'}`}
                onClick={() => setSelectedId((prev) => (prev === n.id ? null : n.id))}
              >
                <rect
                  x={n.x}
                  y={n.y}
                  width={n.w}
                  height={n.h}
                  rx="8"
                  fill="var(--bg-surface)"
                  stroke={n.color}
                  strokeWidth={isSelected ? 2.4 : n.strong ? 1.8 : 1.3}
                  strokeDasharray={n.dashed ? '4 2' : undefined}
                />
                <rect
                  x={n.x}
                  y={n.y}
                  width={n.w}
                  height={n.h}
                  rx="8"
                  fill={n.color}
                  fillOpacity={isSelected ? 0.14 : n.strong ? 0.09 : 0.04}
                  pointerEvents="none"
                />

                {n.badge && (
                  <>
                    <circle cx={n.x + 18} cy={n.y + 19} r="10" fill={n.color} />
                    <text x={n.x + 18} y={n.y + 23} textAnchor="middle" fontSize="12" fontWeight="700" fill="#ffffff">
                      {n.badge}
                    </text>
                  </>
                )}

                <text x={titleX} y={titleY} fontSize="13" fontWeight="700" fill="var(--text-primary)">
                  {n.title}
                </text>

                {n.sub3 ? (
                  <>
                    <text x={n.x + 12} y={n.y + 42} fontSize="12" fill="var(--text-secondary)">
                      {n.sub1}
                    </text>
                    <text x={n.x + 12} y={n.y + 58} fontSize="12" fill="var(--text-secondary)">
                      {n.sub3}
                    </text>
                    <text x={n.x + 12} y={n.y + 74} fontSize="12" fontWeight="500" fill={n.color}>
                      {n.sub2}
                    </text>
                  </>
                ) : n.sub2 ? (
                  <>
                    <text x={n.x + 12} y={n.y + 43} fontSize="12" fill="var(--text-secondary)">
                      {n.sub1}
                    </text>
                    <text x={n.x + 12} y={n.y + 57} fontSize="12" fontWeight="500" fill={n.color}>
                      {n.sub2}
                    </text>
                  </>
                ) : (
                  <text x={n.x + 12} y={n.y + 43} fontSize="12" fill="var(--text-secondary)">
                    {n.sub1}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="arch-footer">
        <span className="arch-info-text">{selectedNode ? selectedNode.info : DEFAULT_INFO}</span>
        {selectedNode && (
          <button type="button" className="mini-btn" onClick={() => setSelectedId(null)}>
            Clear
          </button>
        )}
      </div>
    </section>
  );
}
