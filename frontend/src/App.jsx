import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import axios from 'axios';
import * as $3Dmol from '3dmol';
import ArchitectureDiagram from './components/ArchitectureDiagram';
import {
  Activity,
  AlertCircle,
  ArrowLeftRight,
  ArrowRight,
  ArrowUpDown,
  BarChart2,
  Check,
  Copy,
  Cpu,
  Download,
  FileText,
  Filter,
  HelpCircle,
  Layers,
  LayoutGrid,
  Maximize2,
  Minimize2,
  Moon,
  Plus,
  RotateCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Table,
  Terminal,
  Upload,
  X,
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_BASE || '';

const getInterpretation = (ddg) => {
  if (ddg === undefined || ddg === null) {
    return { label: 'Unknown', color: '#86868b', bg: 'rgba(118, 118, 128, 0.12)' };
  }
  if (ddg < -1.0) {
    return { label: 'Strongly Stabilizing', color: '#248a3d', bg: 'rgba(52, 199, 89, 0.14)' };
  }
  if (ddg < -0.2) {
    return { label: 'Stabilizing', color: '#248a3d', bg: 'rgba(52, 199, 89, 0.12)' };
  }
  if (ddg <= 0.2) {
    return { label: 'Neutral', color: '#515154', bg: 'rgba(118, 118, 128, 0.12)' };
  }
  if (ddg <= 1.0) {
    return { label: 'Destabilizing', color: '#d70015', bg: 'rgba(255, 59, 48, 0.11)' };
  }
  return { label: 'Strongly Destabilizing', color: '#d70015', bg: 'rgba(255, 59, 48, 0.14)' };
};

const parseMutationToken = (mut) => {
  const token = mut.trim();
  const colonMatch = token.match(/^([A-Za-z0-9]+):([A-Za-z-])(-?\d+)[A-Za-z]?([A-Za-z-])$/);
  if (colonMatch) {
    return {
      chain: colonMatch[1],
      wt: colonMatch[2],
      pos: parseInt(colonMatch[3], 10),
      mutAa: colonMatch[4],
    };
  }
  const stdMatch = token.match(/^([A-Za-z-])([A-Za-z0-9])(-?\d+)[A-Za-z]?([A-Za-z-])$/);
  if (stdMatch) {
    return {
      chain: stdMatch[2],
      wt: stdMatch[1],
      pos: parseInt(stdMatch[3], 10),
      mutAa: stdMatch[4],
    };
  }
  return null;
};

const AA_ORDER = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'];

const parseChainGroups = (chainsStr) => {
  const parts = (chainsStr || '').split('_');
  const ab = parts[0] ? parts[0].trim().split('').filter(Boolean) : [];
  const ag = parts[1] ? parts[1].trim().split('').filter(Boolean) : [];
  return { ab, ag };
};

const extractErrorMessage = (err) => {
  if (err?.response?.data?.detail) return err.response.data.detail;
  if (err?.response?.data?.error) return err.response.data.error;
  return err?.message || 'Unexpected request error';
};

const MIN_COMBO_POS = 2;
const MAX_COMBO_POS = 4;

const parsePosKey = (posKey) => {
  const idx = (posKey || '').indexOf(':');
  if (idx <= 0) return null;
  const chain = posKey.slice(0, idx).trim();
  const resi = parseInt(posKey.slice(idx + 1), 10);
  return chain && Number.isFinite(resi) ? { chain, resi } : null;
};

function App() {
  const [page, setPage] = useState('workbench'); // 'overview' | 'workbench' | 'model' | 'architecture' | 'docs'
  const [workflowMode, setWorkflowMode] = useState('single'); // 'single' | 'multi' | 'screen' | 'alanine'

  // Structure & chain selection state (no manual text entry required)
  const [structures, setStructures] = useState([]);
  const [pdbFile, setPdbFile] = useState('1a22.pdb');
  const [structureMeta, setStructureMeta] = useState(null);
  const [chainRoles, setChainRoles] = useState({ A: 'ab', B: 'ag' });
  const [chainsStr, setChainsStr] = useState('A_B');
  const [dragOver, setDragOver] = useState(false);

  // Target residue selection state
  const [singlePos, setSinglePos] = useState('A:25');
  const [multiPositions, setMultiPositions] = useState(['A:25', 'A:26']);
  const [comboAddPos, setComboAddPos] = useState('');
  const [topK, setTopK] = useState(2);
  const [useUncertainty, setUseUncertainty] = useState(false);
  const activeTargetSelsRef = useRef(null);

  // Results, filtering, sorting & history
  const [results, setResults] = useState([]);
  const [screenResults, setScreenResults] = useState([]);
  const [screenMatrix, setScreenMatrix] = useState([]);
  const [alanineResults, setAlanineResults] = useState([]);
  const [resultsView, setResultsView] = useState('table'); // 'table' | 'visual'
  const [runHistory, setRunHistory] = useState([]);
  const [sortBy, setSortBy] = useState('ddg'); // 'ddg' | 'pos'

  const [onlyStabilizing, setOnlyStabilizing] = useState(false);
  const [onlyLowRisk, setOnlyLowRisk] = useState(false);
  const [selectedExplanation, setSelectedExplanation] = useState(null);
  const [copiedMut, setCopiedMut] = useState(false);

  const [loading, setLoading] = useState(false);
  const [screenProgress, setScreenProgress] = useState(null);
  const [inspecting, setInspecting] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [benchmarks, setBenchmarks] = useState(null);
  const [benchmarkSplit, setBenchmarkSplit] = useState('m305');
  const [rcsbId, setRcsbId] = useState('');

  // 3Dmol viewer state
  const [repStyle, setRepStyle] = useState('cartoon'); // 'cartoon' | 'stick' | 'surface'
  const [colorMode, setColorMode] = useState('chain'); // 'chain' | 'spectrum'
  const [showContacts, setShowContacts] = useState(true);
  const [showInterfaceFootprint, setShowInterfaceFootprint] = useState(false);
  const [studioLight, setStudioLight] = useState(false);
  const [isSpinning, setIsSpinning] = useState(false);
  const [resultsExpanded, setResultsExpanded] = useState(false);

  const viewerRef = useRef(null);
  const containerRef = useRef(null);
  const fileInputRef = useRef(null);
  const resultsRef = useRef(null);
  const onResidueClickRef = useRef(null);
  const pdbFileRef = useRef(pdbFile);
  const studioLightRef = useRef(studioLight);
  const isSpinningRef = useRef(isSpinning);
  const loadPdbRef = useRef(null);
  const pdbLoadSeqRef = useRef(0);
  const bootstrappedRef = useRef(false);
  const startupErrorRef = useRef(false);

  useEffect(() => {
    pdbFileRef.current = pdbFile;
  }, [pdbFile]);

  useEffect(() => {
    studioLightRef.current = studioLight;
  }, [studioLight]);

  useEffect(() => {
    isSpinningRef.current = isSpinning;
  }, [isSpinning]);

  const isViewerPage = page === 'workbench';

  const fetchStructures = useCallback(async () => {
    try {
      const res = await axios.get(`${API_BASE}/structures`);
      setStructures(res.data?.structures || []);
    } catch {
      // Backend might be starting up
    }
  }, []);

  const applyInspectionData = useCallback((data) => {
    setStructureMeta(data);

    const effective = data.suggested_chains;
    setChainsStr(effective);

    const { ab, ag } = parseChainGroups(effective);
    const roles = {};
    for (const ch of data.chains || []) {
      if (ab.includes(ch.id)) roles[ch.id] = 'ab';
      else if (ag.includes(ch.id)) roles[ch.id] = 'ag';
      else roles[ch.id] = 'off';
    }
    setChainRoles(roles);

    const abOpts = [];
    for (const cid of ab) {
      for (const r of data.residues_by_chain?.[cid] || []) {
        abOpts.push({ key: `${cid}:${r.pos}`, isInterface: r.is_interface });
      }
    }
    const preferred = abOpts.filter((o) => o.isInterface);
    const pool = preferred.length > 0 ? preferred : abOpts;
    if (pool.length > 0) {
      const validKeys = new Set(abOpts.map((o) => o.key));
      setSinglePos((prev) => (validKeys.has(prev) ? prev : pool[0].key));
      setMultiPositions((prev) => {
        const kept = prev.filter((k) => validKeys.has(k));
        if (kept.length > 0) return kept;
        return pool.slice(0, Math.min(2, pool.length)).map((o) => o.key);
      });
    }
  }, []);

  const inspectStructure = useCallback(async (filename, requestedChains = null) => {
    setInspecting(true);
    try {
      const params = requestedChains ? { chains: requestedChains } : {};
      const res = await axios.get(`${API_BASE}/structures/${encodeURIComponent(filename)}/inspect`, { params });
      applyInspectionData(res.data);
      return true;
    } catch (e) {
      setErrorMsg(`Failed to inspect '${filename}': ${extractErrorMessage(e)}`);
      return false;
    } finally {
      setInspecting(false);
    }
  }, [applyInspectionData]);

  const applyViewerStyle = useCallback(
    (highlightList = null, contactList = null) => {
      const viewer = viewerRef.current;
      if (!viewer) return;

      viewer.removeAllSurfaces();
      viewer.removeAllLabels();
      const { ab, ag } = parseChainGroups(chainsStr);

      if (colorMode === 'spectrum') {
        const specStyle =
          repStyle === 'stick'
            ? { stick: { radius: 0.16, colorscheme: 'spectrum' } }
            : { cartoon: { color: 'spectrum' } };
        viewer.setStyle({}, specStyle);
      } else {
        const baseStyle =
          repStyle === 'stick'
            ? { stick: { radius: 0.15, color: '#64748b' } }
            : { cartoon: { color: '#64748b' } };
        viewer.setStyle({}, baseStyle);

        if (ab.length > 0) {
          const abStyle =
            repStyle === 'stick'
              ? { stick: { radius: 0.16, color: '#60a5fa' } }
              : { cartoon: { color: '#60a5fa' } };
          viewer.setStyle({ chain: ab }, abStyle);
        }
        if (ag.length > 0) {
          const agStyle =
            repStyle === 'stick'
              ? { stick: { radius: 0.16, color: '#f59e0b' } }
              : { cartoon: { color: '#f59e0b' } };
          viewer.setStyle({ chain: ag }, agStyle);
        }
      }

      if (repStyle === 'surface') {
        if (ab.length > 0) {
          viewer.addSurface($3Dmol.SurfaceType.VDW, { opacity: 0.7, color: '#3b82f6' }, { chain: ab });
        }
        if (ag.length > 0) {
          viewer.addSurface($3Dmol.SurfaceType.VDW, { opacity: 0.7, color: '#f59e0b' }, { chain: ag });
        }
        if (ab.length === 0 && ag.length === 0) {
          viewer.addSurface($3Dmol.SurfaceType.VDW, { opacity: 0.72, colorscheme: 'spectrum' }, {});
        }
      }

      if (showInterfaceFootprint && structureMeta?.interface_positions?.length > 0) {
        for (const posKey of structureMeta.interface_positions) {
          const [c, pStr] = posKey.split(':');
          viewer.addStyle(
            { chain: c, resi: parseInt(pStr, 10) },
            { stick: { radius: 0.12, colorscheme: 'cyanCarbon' } }
          );
        }
      }

      if (showContacts && contactList && contactList.length > 0) {
        for (const c of contactList) {
          viewer.addStyle(
            { chain: c.chain, resi: c.position },
            { stick: { radius: 0.18, colorscheme: 'yellowCarbon' } }
          );
        }
      }

      if (highlightList && highlightList.length > 0) {
        for (const sel of highlightList) {
          const matchedAtoms = viewer.selectedAtoms(sel);
          if (!matchedAtoms || matchedAtoms.length === 0) continue;
          const anchor = matchedAtoms.find((a) => a.atom === 'CA') || matchedAtoms[0];
          viewer.setStyle(sel, {
            cartoon: { color: studioLight ? '#1d1d1f' : '#ffffff' },
            stick: { radius: 0.25, colorscheme: 'greenCarbon' },
          });
          viewer.addStyle(sel, {
            sphere: { radius: 0.68, color: '#34c759', opacity: 0.8 },
          });
          viewer.addLabel(`${sel.chain}:${sel.resi}`, {
            position: { x: anchor.x, y: anchor.y, z: anchor.z },
            alignment: 'center',
            useScreen: false,
            backgroundColor: studioLight ? '#ffffff' : '#1c1c1e',
            backgroundOpacity: 0.9,
            borderColor: '#34c759',
            borderThickness: 1,
            fontColor: studioLight ? '#1d1d1f' : '#f5f5f7',
            fontSize: 12,
            inFront: true,
          });
        }
      }

      viewer.setClickable({}, false, () => {});
      if (ab.length > 0) {
        viewer.setClickable({ chain: ab }, true, (atom) => {
          if (atom && atom.chain !== undefined && atom.resi !== undefined) {
            onResidueClickRef.current?.(`${atom.chain}:${atom.resi}`);
          }
        });
      }

      viewer.render();
    },
    [chainsStr, colorMode, repStyle, showContacts, showInterfaceFootprint, structureMeta, studioLight]
  );

  const loadPdb = useCallback(
    async (filename) => {
      const targetViewer = viewerRef.current;
      if (!targetViewer) return;
      const reqSeq = ++pdbLoadSeqRef.current;
      try {
        const response = await axios.get(`${API_BASE}/pdb/${encodeURIComponent(filename)}`, {
          responseType: 'text',
        });
        if (viewerRef.current !== targetViewer || pdbLoadSeqRef.current !== reqSeq) return;
        targetViewer.clear();
        targetViewer.addModel(response.data, 'pdb');
        applyViewerStyle(activeTargetSelsRef.current);
        targetViewer.zoomTo();
        targetViewer.render();
        startupErrorRef.current = false;
      } catch (e) {
        if (viewerRef.current !== targetViewer || pdbLoadSeqRef.current !== reqSeq) return;
        startupErrorRef.current = !bootstrappedRef.current;
        setErrorMsg(`Failed to load PDB '${filename}': ${extractErrorMessage(e)}`);
      }
    },
    [applyViewerStyle]
  );

  useEffect(() => {
    loadPdbRef.current = loadPdb;
  }, [loadPdb]);

  useEffect(() => {
    let cancelled = false;
    let retryTimer = null;

    const bootstrap = async () => {
      try {
        const healthRes = await axios.get(`${API_BASE}/health`);
        if (cancelled) return;
        const healthData = healthRes.data;
        setHealth(healthData);

        if (healthData?.model_loaded) {
          if (!bootstrappedRef.current) {
            bootstrappedRef.current = true;
            await Promise.all([
              fetchStructures(),
              inspectStructure(pdbFileRef.current),
            ]);
            if (cancelled) return;
            setErrorMsg(null);
            loadPdbRef.current?.(pdbFileRef.current);
          }
          return;
        }
      } catch {
        if (cancelled) return;
        setHealth({ status: 'offline' });
      }
      retryTimer = setTimeout(bootstrap, 2000);
    };

    bootstrap();
    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, [fetchStructures, inspectStructure]);

  useEffect(() => {
    if (!isViewerPage || !containerRef.current) return undefined;
    const container = containerRef.current;
    container.replaceChildren();
    const viewer = $3Dmol.createViewer(container, {
      backgroundColor: studioLightRef.current ? '#eff2f7' : '#14161c',
    });
    viewerRef.current = viewer;
    if (bootstrappedRef.current) {
      loadPdbRef.current?.(pdbFileRef.current);
    }
    if (isSpinningRef.current) {
      viewer.spin('vy', 0.6);
    }
    return () => {
      viewer.spin(false);
      viewer.clear();
      container.replaceChildren();
      if (viewerRef.current === viewer) {
        viewerRef.current = null;
      }
    };
  }, [isViewerPage]);

  useEffect(() => {
    if (!isViewerPage || !containerRef.current || typeof ResizeObserver === 'undefined') return undefined;
    const obs = new ResizeObserver(() => {
      if (viewerRef.current) {
        viewerRef.current.resize();
        viewerRef.current.render();
      }
    });
    obs.observe(containerRef.current);
    return () => obs.disconnect();
  }, [isViewerPage]);

  useEffect(() => {
    if (viewerRef.current) {
      viewerRef.current.setBackgroundColor(studioLight ? 0xeff2f7 : 0x14161c);
      viewerRef.current.render();
    }
  }, [studioLight]);

  useEffect(() => {
    const sels = selectedExplanation
      ? selectedExplanation.mutationStr
          .split(',')
          .map((m) => parseMutationToken(m))
          .filter(Boolean)
          .map((p) => ({ chain: p.chain, resi: p.pos }))
      : workflowMode === 'single'
      ? [parsePosKey(singlePos)].filter(Boolean)
      : workflowMode === 'multi'
      ? multiPositions.map(parsePosKey).filter(Boolean)
      : null;
    activeTargetSelsRef.current = sels;
    if (!viewerRef.current) return;
    const contacts = selectedExplanation
      ? selectedExplanation.contexts.flatMap((c) => c.partner_contacts || [])
      : null;
    applyViewerStyle(sels, contacts);
  }, [
    repStyle,
    colorMode,
    chainsStr,
    showContacts,
    showInterfaceFootprint,
    selectedExplanation,
    workflowMode,
    singlePos,
    multiPositions,
    applyViewerStyle,
  ]);

  useEffect(() => {
    if (viewerRef.current) {
      viewerRef.current.spin(isSpinning ? 'vy' : false, 0.6);
    }
  }, [isSpinning]);

  useEffect(() => {
    if (page === 'model') {
      if (!modelInfo) {
        axios
          .get(`${API_BASE}/model-info`)
          .then((res) => setModelInfo(res.data))
          .catch(() => {});
      }
      if (!benchmarks) {
        axios
          .get(`${API_BASE}/benchmarks`)
          .then((res) => setBenchmarks(res.data))
          .catch(() => {});
      }
    }
  }, [page, modelInfo, benchmarks]);

  // Antibody residue options for dropdowns
  const antibodyResidueOptions = useMemo(() => {
    if (!structureMeta?.residues_by_chain) return { iface: [], nonIface: [], all: [] };
    const { ab } = parseChainGroups(chainsStr);
    const iface = [];
    const nonIface = [];
    for (const cid of ab) {
      for (const r of structureMeta.residues_by_chain[cid] || []) {
        const opt = {
          key: `${cid}:${r.pos}`,
          aa: r.aa,
          chain: cid,
          pos: r.pos,
          label: `${cid}:${r.pos} · ${r.aa}${r.is_interface ? ' · Interface' : ''}`,
          isInterface: r.is_interface,
        };
        if (r.is_interface) iface.push(opt);
        else nonIface.push(opt);
      }
    }
    return { iface, nonIface, all: [...iface, ...nonIface] };
  }, [structureMeta, chainsStr]);

  const activeRows = useMemo(() => {
    let raw = results;
    if (workflowMode === 'screen') raw = screenResults;
    else if (workflowMode === 'alanine') raw = alanineResults;

    const filtered = raw.filter((r) => {
      if (onlyStabilizing && r.ddg >= -0.2) return false;
      if (onlyLowRisk && r.developability && r.developability.risk_level !== 'low') return false;
      return true;
    });

    if (sortBy === 'pos') {
      return [...filtered].sort((a, b) => {
        const pa = parseMutationToken(a.mutation.split(',')[0]);
        const pb = parseMutationToken(b.mutation.split(',')[0]);
        if (!pa || !pb) return 0;
        if (pa.chain !== pb.chain) return pa.chain.localeCompare(pb.chain);
        return pa.pos - pb.pos;
      });
    }
    return filtered;
  }, [workflowMode, screenResults, alanineResults, results, onlyStabilizing, onlyLowRisk, sortBy]);

  const heatmapGrid = useMemo(() => {
    const source = screenMatrix.length > 0 ? screenMatrix : screenResults;
    if (source.length === 0) return null;
    const rowsByPos = new Map();
    for (const r of source) {
      const tok = parseMutationToken(r.mutation.split(',')[0]);
      if (!tok) continue;
      const posKey = r.position || `${tok.chain}:${tok.pos}`;
      if (!rowsByPos.has(posKey)) {
        rowsByPos.set(posKey, { posKey, chain: tok.chain, pos: tok.pos, wt: tok.wt, cells: {} });
      }
      rowsByPos.get(posKey).cells[tok.mutAa] = r;
    }
    const rows = Array.from(rowsByPos.values()).sort((a, b) =>
      a.chain !== b.chain ? a.chain.localeCompare(b.chain) : a.pos - b.pos
    );
    return rows;
  }, [screenMatrix, screenResults]);

  const summaryKpis = useMemo(() => {
    if (activeRows.length === 0) return null;
    const best = activeRows.reduce((min, r) => (r.ddg < min ? r.ddg : min), Infinity);
    const stabilizingCount = activeRows.filter((r) => r.ddg < -0.2).length;
    const safeCount = activeRows.filter((r) => !r.developability || r.developability.risk_level === 'low').length;
    return { best, stabilizingCount, safeCount };
  }, [activeRows]);

  const maxAbsDdg = useMemo(() => {
    if (activeRows.length === 0) return 1.0;
    return Math.max(1.0, ...activeRows.map((r) => Math.abs(r.ddg)));
  }, [activeRows]);

  const handleSelectStructure = async (filename) => {
    setErrorMsg(null);
    setSelectedExplanation(null);
    setResults([]);
    setScreenResults([]);
    setScreenMatrix([]);
    setAlanineResults([]);
    setPdbFile(filename);
    await inspectStructure(filename);
    await loadPdb(filename);
  };

  const handleChainRoleChange = async (chainId, nextRole) => {
    const nextRoles = { ...chainRoles, [chainId]: nextRole };
    const ab = Object.keys(nextRoles).filter((k) => nextRoles[k] === 'ab').join('');
    const ag = Object.keys(nextRoles).filter((k) => nextRoles[k] === 'ag').join('');
    if (!ab || !ag) {
      setErrorMsg('Assign at least one Antibody (Ab) chain and one Antigen (Ag) chain.');
      return;
    }
    setErrorMsg(null);
    setSelectedExplanation(null);
    setResults([]);
    setScreenResults([]);
    setScreenMatrix([]);
    setAlanineResults([]);
    const nextChains = `${ab}_${ag}`;
    await inspectStructure(pdbFile, nextChains);
  };

  const handleSwapChains = async () => {
    const { ab, ag } = parseChainGroups(chainsStr);
    if (ab.length === 0 || ag.length === 0) return;
    const swapped = `${ag.join('')}_${ab.join('')}`;
    setErrorMsg(null);
    setSelectedExplanation(null);
    setResults([]);
    setScreenResults([]);
    setScreenMatrix([]);
    setAlanineResults([]);
    await inspectStructure(pdbFile, swapped);
  };

  const uploadPdbFile = async (file) => {
    if (!file) return;
    setLoading(true);
    setErrorMsg(null);
    setSelectedExplanation(null);
    setResults([]);
    setScreenResults([]);
    setScreenMatrix([]);
    setAlanineResults([]);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await axios.post(`${API_BASE}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      if (res.data.error) {
        setErrorMsg(`Upload parsing error: ${res.data.error}`);
      } else {
        setPdbFile(res.data.filename);
        await fetchStructures();
        await inspectStructure(res.data.filename, res.data.chains);
        await loadPdb(res.data.filename);
      }
    } catch (err) {
      setErrorMsg(`Upload failed: ${extractErrorMessage(err)}`);
    }
    setLoading(false);
    setTimeout(() => {
      resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 60);
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    await uploadPdbFile(file);
    e.target.value = '';
  };

  const handleDropPdb = async (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) await uploadPdbFile(file);
  };

  const handleFetchRcsb = async () => {
    const cleanId = rcsbId.trim().toUpperCase();
    if (!/^[A-Z0-9]{4}$/.test(cleanId)) {
      setErrorMsg('Enter a valid 4-character RCSB PDB ID (e.g. 1CZ8).');
      return;
    }
    setLoading(true);
    setErrorMsg(null);
    setSelectedExplanation(null);
    setResults([]);
    setScreenResults([]);
    setScreenMatrix([]);
    setAlanineResults([]);
    try {
      const res = await axios.post(`${API_BASE}/fetch-pdb`, { pdb_id: cleanId });
      if (res.data.error) {
        setErrorMsg(`RCSB fetch error: ${res.data.error}`);
      } else {
        setRcsbId('');
        setPdbFile(res.data.filename);
        await fetchStructures();
        await inspectStructure(res.data.filename, res.data.chains);
        await loadPdb(res.data.filename);
      }
    } catch (err) {
      setErrorMsg(`RCSB fetch failed: ${extractErrorMessage(err)}`);
    }
    setLoading(false);
    setTimeout(() => {
      resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 60);
  };

  const recordRun = (modeLabel, targetLabel, rows, extra = {}) => {
    if (!rows || rows.length === 0) return;
    const entry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label: `${modeLabel} · ${targetLabel} (${rows.length})`,
      pdb: pdbFile,
      chains: chainsStr,
      mode: workflowMode,
      rows,
      ...extra,
    };
    setRunHistory((prev) => [entry, ...prev].slice(0, 10));
  };

  const handleLoadHistoryRun = async (runId) => {
    const found = runHistory.find((h) => h.id === runId);
    if (!found) return;
    setErrorMsg(null);
    setWorkflowMode(found.mode);
    setSelectedExplanation(null);
    if (found.pdb !== pdbFile || found.chains !== chainsStr) {
      setPdbFile(found.pdb);
      await inspectStructure(found.pdb, found.chains);
      await loadPdb(found.pdb);
    }
    if (found.mode === 'screen') {
      setScreenResults(found.rows);
      setScreenMatrix(found.matrixRows || found.rows);
    } else if (found.mode === 'alanine') {
      setAlanineResults(found.rows);
    } else {
      setResults(found.rows);
    }
  };

  const highlightMutation = useCallback(
    async (mutationStr) => {
      if (!viewerRef.current) return;
      setErrorMsg(null);
      const selections = mutationStr
        .split(',')
        .map((m) => parseMutationToken(m))
        .filter(Boolean)
        .map((p) => ({ chain: p.chain, resi: p.pos }));

      applyViewerStyle(selections);

      if (selections.length === 1) {
        viewerRef.current.zoomTo(selections[0]);
      } else if (selections.length > 1) {
        viewerRef.current.zoomTo({ or: selections });
      }
      viewerRef.current.render();

      try {
        const res = await axios.post(`${API_BASE}/explain`, {
          filename: pdbFile,
          mutation: mutationStr,
          chains: chainsStr.trim(),
        });
        if (res.data?.error) {
          setErrorMsg(`Explanation error: ${res.data.error}`);
          return;
        }
        if (res.data?.contexts) {
          const activeList =
            workflowMode === 'screen'
              ? screenResults.length > 0
                ? screenResults
                : screenMatrix
              : workflowMode === 'alanine'
              ? alanineResults
              : results;
          const match =
            activeList.find((r) => r.mutation === mutationStr) ||
            screenMatrix.find((r) => r.mutation === mutationStr) ||
            results.find((r) => r.mutation === mutationStr) ||
            screenResults.find((r) => r.mutation === mutationStr) ||
            alanineResults.find((r) => r.mutation === mutationStr);
          setSelectedExplanation({
            mutationStr,
            ddg: match?.ddg,
            ddg_std: match?.ddg_std,
            contexts: res.data.contexts,
          });
        }
      } catch (e) {
        setErrorMsg(`Explanation fetch failed: ${extractErrorMessage(e)}`);
      }
    },
    [applyViewerStyle, pdbFile, chainsStr, workflowMode, results, screenResults, screenMatrix, alanineResults]
  );

  const focusContactPair = (mutChain, mutPos, partnerChain, partnerPos) => {
    if (!viewerRef.current) return;
    viewerRef.current.zoomTo({
      or: [
        { chain: mutChain, resi: mutPos },
        { chain: partnerChain, resi: partnerPos },
      ],
    });
    viewerRef.current.render();
  };

  const handleRunAnalysis = async () => {
    setLoading(true);
    setErrorMsg(null);
    setSelectedExplanation(null);
    const mcSamples = useUncertainty ? 5 : 1;

    try {
      if (workflowMode === 'single') {
        setResults([]);
        const res = await axios.post(`${API_BASE}/optimize/single`, {
          filename: pdbFile,
          position: singlePos,
          chains: chainsStr,
          mc_samples: mcSamples,
          include_developability: true,
        });
        if (res.data.error) {
          setErrorMsg(`Optimization error: ${res.data.error}`);
        } else {
          const rows = res.data.results || [];
          setResults(rows);
          recordRun('Single', singlePos, rows);
        }
      } else if (workflowMode === 'multi') {
        if (multiPositions.length < MIN_COMBO_POS || multiPositions.length > MAX_COMBO_POS) {
          setErrorMsg(`Select between ${MIN_COMBO_POS} and ${MAX_COMBO_POS} target residues for Combo optimization.`);
          setLoading(false);
          return;
        }
        setResults([]);
        const res = await axios.post(`${API_BASE}/optimize/multi`, {
          filename: pdbFile,
          positions: multiPositions,
          top_k: topK,
          chains: chainsStr,
          mc_samples: mcSamples,
          include_developability: true,
        });
        if (res.data.error) {
          setErrorMsg(`Optimization error: ${res.data.error}`);
        } else {
          const rows = res.data.results || [];
          setResults(rows);
          recordRun('Combo', multiPositions.join('+'), rows);
        }
      } else if (workflowMode === 'alanine') {
        setAlanineResults([]);
        const res = await axios.post(`${API_BASE}/optimize/alanine-scan`, {
          filename: pdbFile,
          chains: chainsStr,
          mc_samples: mcSamples,
          include_developability: true,
        });
        if (res.data.error) {
          setErrorMsg(`Alanine scan error: ${res.data.error}`);
        } else {
          const rows = res.data.results || [];
          setAlanineResults(rows);
          recordRun('AlaScan', chainsStr, rows);
        }
      } else {
        setScreenResults([]);
        setScreenMatrix([]);
        const startRes = await axios.post(`${API_BASE}/optimize/screen/start`, {
          filename: pdbFile,
          chains: chainsStr,
          mc_samples: mcSamples,
          include_developability: true,
        });
        if (startRes.data.error) {
          setErrorMsg(`Screening error: ${startRes.data.error}`);
        } else {
          const { job_id: jobId, total } = startRes.data;
          setScreenProgress({ done: 0, total, current_residue: '' });

          let finished = false;
          while (!finished) {
            await new Promise((resolve) => setTimeout(resolve, 450));
            const statusRes = await axios.get(`${API_BASE}/optimize/screen/status/${jobId}`);
            const job = statusRes.data;
            setScreenProgress({
              done: job.done ?? 0,
              total: job.total ?? total,
              current_residue: job.current_residue || '',
            });
            if (job.status === 'completed') {
              const rows = job.results || [];
              const matrixRows = job.matrix_results || rows;
              setScreenResults(rows);
              setScreenMatrix(matrixRows);
              recordRun('Screen', chainsStr, rows, { matrixRows });
              finished = true;
            } else if (job.status === 'error') {
              setErrorMsg(`Screening error: ${job.error || 'Background job failed'}`);
              finished = true;
            }
          }
          setScreenProgress(null);
        }
      }
    } catch (err) {
      setScreenProgress(null);
      setErrorMsg(`Request failed: ${extractErrorMessage(err)}`);
    }
    setLoading(false);
    setTimeout(() => {
      resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 60);
  };

  const handleExportCsv = () => {
    if (activeRows.length === 0) return;
    const headers = ['rank', 'mutation', 'ddg_kcal_mol', 'ddg_std', 'position', 'developability_risk'];
    const lines = [
      headers.join(','),
      ...activeRows.map((r, i) =>
        [
          i + 1,
          `"${r.mutation}"`,
          r.ddg.toFixed(4),
          r.ddg_std !== undefined ? r.ddg_std.toFixed(4) : '',
          r.position || '',
          r.developability?.risk_level || '',
        ].join(',')
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${pdbFile.replace(/\.pdb$/i, '')}_${workflowMode}_ddg.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleExportFasta = () => {
    const targetMut = selectedExplanation?.mutationStr || activeRows[0]?.mutation;
    if (!targetMut || !structureMeta?.residues_by_chain) return;
    const { ab } = parseChainGroups(chainsStr);
    const parsedMuts = targetMut.split(',').map((m) => parseMutationToken(m)).filter(Boolean);
    const mutMap = new Map();
    for (const pm of parsedMuts) {
      mutMap.set(`${pm.chain}:${pm.pos}`, pm.mutAa);
    }

    const blocks = [];
    for (const cid of ab) {
      const resList = structureMeta.residues_by_chain[cid] || [];
      if (resList.length === 0) continue;
      const seq = resList.map((r) => mutMap.get(`${cid}:${r.pos}`) || r.aa).join('');
      const wrapped = seq.match(/.{1,60}/g)?.join('\n') || seq;
      blocks.push(`>${pdbFile.replace(/\.pdb$/i, '')}_chain_${cid}|mut=${targetMut}\n${wrapped}`);
    }
    if (blocks.length === 0) return;

    const blob = new Blob([`${blocks.join('\n')}\n`], { type: 'text/plain;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${pdbFile.replace(/\.pdb$/i, '')}_${targetMut.replace(/[^A-Za-z0-9_-]+/g, '_')}.fasta`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleExportPyml = () => {
    const targetMut = selectedExplanation?.mutationStr || activeRows[0]?.mutation;
    if (!targetMut) return;
    const { ab, ag } = parseChainGroups(chainsStr);
    const parsedMuts = targetMut.split(',').map((m) => parseMutationToken(m)).filter(Boolean);
    const mutSel = parsedMuts.map((m) => `(chain ${m.chain} and resi ${m.pos})`).join(' or ');
    if (!mutSel) return;

    const lines = [
      `# abCAN-DRUGS PyMOL inspection script for ${pdbFile} (${targetMut})`,
      `load ${pdbFile}`,
      'bg_color white',
      'hide everything',
      'show cartoon, all',
      ...(ab.length > 0 ? [`color marine, chain ${ab.join('+')}`] : []),
      ...(ag.length > 0 ? [`color tv_orange, chain ${ag.join('+')}`] : []),
      `select mutant_site, ${mutSel}`,
      'show sticks, mutant_site',
      'color tv_green, mutant_site',
      ...(ag.length > 0 ? [`distance partner_contacts, mutant_site, chain ${ag.join('+')}, 5.0`] : []),
      'zoom mutant_site, 8',
    ];
    const blob = new Blob([`${lines.join('\n')}\n`], { type: 'text/plain;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${pdbFile.replace(/\.pdb$/i, '')}_${targetMut.replace(/[^A-Za-z0-9_-]+/g, '_')}.pml`;
    link.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    onResidueClickRef.current = (posKey) => {
      if (!posKey) return;
      const info = antibodyResidueOptions.all?.find((o) => o.key === posKey);
      if (!info) return;
      setSelectedExplanation(null);
      if (workflowMode === 'multi') {
        setMultiPositions((prev) => {
          if (prev.includes(posKey)) return prev.filter((p) => p !== posKey);
          if (prev.length >= MAX_COMBO_POS) return prev;
          return [...prev, posKey];
        });
      } else {
        setSinglePos(posKey);
        if (workflowMode !== 'single') {
          setWorkflowMode('single');
        }
      }
    };
  }, [antibodyResidueOptions, workflowMode]);

  const handleCopyMutation = (text) => {
    navigator.clipboard?.writeText(text);
    setCopiedMut(true);
    setTimeout(() => setCopiedMut(false), 1500);
  };

  const openPage = (nextPage, modeOverride = null) => {
    setErrorMsg(null);
    const nextMode = modeOverride || workflowMode;
    if (nextPage !== page || nextMode !== workflowMode) {
      setSelectedExplanation(null);
    }
    setPage(nextPage === 'screening' ? 'workbench' : nextPage);
    if (modeOverride) {
      setWorkflowMode(modeOverride);
    } else if (nextPage === 'screening') {
      setWorkflowMode('screen');
    }
  };

  const handleTableKeyDown = (e) => {
    if (activeRows.length === 0) return;
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    const curIdx = activeRows.findIndex((r) => r.mutation === selectedExplanation?.mutationStr);
    const nextIdx =
      e.key === 'ArrowDown'
        ? Math.min(activeRows.length - 1, curIdx + 1)
        : Math.max(0, curIdx <= 0 ? 0 : curIdx - 1);
    highlightMutation(activeRows[nextIdx].mutation);
  };

  const { ab: abChains, ag: agChains } = parseChainGroups(chainsStr);
  const selectedInterp = selectedExplanation ? getInterpretation(selectedExplanation.ddg) : null;

  const featuredStructures = structures.filter((s) => s.featured || s.source === 'uploaded');
  const libraryStructures = structures.filter((s) => !s.featured && s.source !== 'uploaded');

  return (
    <div className="app-shell">
      {/* Top Application Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <button className="brand" onClick={() => openPage('overview')}>
            <span className="brand-mark">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
                <path d="M12 20v-7" />
                <path d="M12 13L5 5" />
                <path d="M12 13l7-8" />
                <circle cx="5" cy="5" r="2" fill="currentColor" />
                <circle cx="19" cy="5" r="2" fill="currentColor" />
              </svg>
            </span>
            <span className="brand-name">abCAN-DRUGS</span>
            <span className="brand-tag">ΔΔG</span>
          </button>

          <span className="topbar-divider" />

          <div className="context-crumb">
            <span className="crumb-pill">{pdbFile}</span>
            <span className="crumb-pill">{chainsStr || '—'}</span>
          </div>
        </div>

        <nav className="topbar-nav" aria-label="Primary navigation">
          <button className={`nav-tab ${page === 'overview' ? 'active' : ''}`} onClick={() => openPage('overview')}>
            Overview
          </button>
          <button className={`nav-tab ${page === 'workbench' ? 'active' : ''}`} onClick={() => openPage('workbench')}>
            Workbench
          </button>
          <button className={`nav-tab ${page === 'model' ? 'active' : ''}`} onClick={() => openPage('model')}>
            Model
          </button>
          <button className={`nav-tab ${page === 'architecture' ? 'active' : ''}`} onClick={() => openPage('architecture')}>
            Architecture
          </button>
          <button className={`nav-tab ${page === 'docs' ? 'active' : ''}`} onClick={() => openPage('docs')}>
            Docs
          </button>
        </nav>

        <div className="topbar-right">
          <div className="status-chip" title="Backend inference server status">
            <span className={`status-dot ${health?.model_loaded ? 'online' : health?.status === 'offline' ? 'offline' : ''}`} />
            <span className="mono">
              {health?.model_loaded ? `Ready · ${String(health.device).toUpperCase()}` : health?.status === 'offline' ? 'API Offline' : 'Connecting'}
            </span>
          </div>
        </div>
      </header>

      {errorMsg && (
        <div className="error-banner" role="alert">
          <div className="error-banner-msg">
            <AlertCircle size={15} />
            <span>{errorMsg}</span>
          </div>
          <button className="icon-btn" onClick={() => setErrorMsg(null)} aria-label="Dismiss error">
            <X size={15} />
          </button>
        </div>
      )}

      {page === 'overview' ? (
        <main className="overview-page">
          <div className="overview-container">
            <section className="hero-block">
              <span className="hero-eyebrow">Structure-Based Antibody Engineering</span>
              <h1 className="hero-title">Predict &amp; optimize antibody–antigen binding affinity.</h1>
              <p className="hero-subtitle">
                Select any complex from the 340+ structure library or drop a custom PDB, assign antibody and antigen
                chains with one click, and evaluate ΔΔG across single sites, combinatorial designs, interface footprints,
                and Alanine hotspot scans.
              </p>
              <div className="hero-actions">
                <button className="btn-primary" onClick={() => openPage('workbench', 'single')}>
                  Open Workbench <ArrowRight size={15} />
                </button>
                <button className="btn-secondary" onClick={() => openPage('workbench', 'screen')}>
                  <Search size={15} /> Run Interface Screen
                </button>
                <button className="btn-secondary" onClick={() => openPage('architecture')}>
                  <Cpu size={15} /> System Architecture
                </button>
              </div>
            </section>

            <section className="capability-grid">
              <div className="capability-card">
                <div className="capability-icon" style={{ background: 'var(--apple-blue-soft)', color: 'var(--apple-blue)' }}>
                  <SlidersHorizontal size={17} strokeWidth={1.8} />
                </div>
                <div className="capability-title">Guided Selection &amp; MC Uncertainty</div>
                <p className="capability-desc">
                  Pick structures, chain roles, and interface residues visually with optional 5× MC-Dropout ±σ
                  confidence bounds and sequence liability checks.
                </p>
              </div>

              <div className="capability-card">
                <div className="capability-icon" style={{ background: 'var(--apple-green-soft)', color: 'var(--apple-green)' }}>
                  <Layers size={17} strokeWidth={1.8} />
                </div>
                <div className="capability-title">5.0 Å Interface &amp; Alanine Scan</div>
                <p className="capability-desc">
                  Screen the paratope footprint in batched forward passes or run an Alanine scan to map binding
                  hotspots.
                </p>
              </div>

              <div className="capability-card">
                <div className="capability-icon" style={{ background: 'var(--apple-orange-soft)', color: 'var(--apple-orange)' }}>
                  <Cpu size={17} strokeWidth={1.8} />
                </div>
                <div className="capability-title">Interactive 3D Contact Inspector</div>
                <p className="capability-desc">
                  Inspect mutated side chains, partner contacts within 5.0 Å, and full interface footprints directly in
                  3D.
                </p>
              </div>
            </section>
          </div>
        </main>
      ) : page === 'model' ? (
        <main className="docs-page">
          <div className="docs-grid">
            <section className="docs-card">
              <h2><Cpu size={17} color="#0ea5e9" /> abCAN Architecture</h2>
              <p className="docs-p">
                <strong>abCAN</strong> (Attention Network for Predicting Mutant Antibody Affinity) predicts binding
                free-energy changes (ΔΔG in kcal/mol) directly from wild-type antibody–antigen backbone coordinates.
              </p>
              <ul className="docs-list">
                <li><strong>PSE (<code>coord_mpn</code>):</strong> k-NN spatial graph (k=9) on Cα atoms encoding backbone dihedrals, Gaussian RBF distances, sequence offsets, and local quaternion frames.</li>
                <li><strong>RPSE (<code>seq_mpn</code>):</strong> Conditioned residue-type message passing over wildtype and mutant sequence embeddings.</li>
                <li><strong>CRPSE (<code>rnn</code> + dual attention):</strong> BiGRU sequential context combined with global and interface-focused attention.</li>
                <li><strong>Antisymmetric Readout:</strong> Computes <code>MLP([h_wt, h_mut]) - MLP([h_mut, h_wt])</code> so ΔΔG(WT→Mut) = -ΔΔG(Mut→WT).</li>
              </ul>
            </section>

            <section className="docs-card">
              <h2>Active Checkpoint &amp; Training Provenance</h2>
              <div className="kv-table">
                <span className="kv-k">Device</span>
                <span className="kv-v">{modelInfo?.device || health?.device || 'Connecting...'}</span>
                <span className="kv-k">Checkpoint</span>
                <span className="kv-v">{modelInfo?.checkpoint || 'ckpt/pre-trained_model.pt'}</span>
                <span className="kv-k">Source</span>
                <span className="kv-v">
                  {modelInfo?.training_metadata ? 'Custom Local Run' : 'Pretrained abCAN (ChenGong57/abCAN)'}
                </span>
                <span className="kv-k">Sequence Embedding</span>
                <span className="kv-v">{modelInfo?.config?.esm ? 'ESM-2 650M' : 'Trainable 21-AA (W_s)'}</span>
                <span className="kv-k">Hidden Size / Depth</span>
                <span className="kv-v">{modelInfo?.config ? `${modelInfo.config.hidden_size} / ${modelInfo.config.depth} layers` : '128 / 4 layers'}</span>
                <span className="kv-k">Max Nodes (L_max)</span>
                <span className="kv-v">{modelInfo?.config?.L_max ?? 450}</span>
                <span className="kv-k">Train Custom Weights</span>
                <span className="kv-v">python scripts/train.py --save_path ckpt/custom_model.pt</span>
              </div>
            </section>

            {benchmarks?.available && (() => {
              const availableSplits = [
                { id: 'm305', label: 'M305 Antibodies' },
                { id: 'antibody_test', label: 'Unseen Antibodies' },
                { id: 'test', label: 'Unseen General Proteins' },
              ].filter((s) => benchmarks.splits?.[s.id]?.summary?.metrics);
              const activeSplitId = benchmarks.splits?.[benchmarkSplit]?.summary?.metrics
                ? benchmarkSplit
                : availableSplits[0]?.id;
              const activeEntry =
                (activeSplitId ? benchmarks.splits[activeSplitId] : null) || {
                  summary: benchmarks.summary,
                  points: benchmarks.points,
                };
              const activeSummary = activeEntry?.summary;
              const activePoints = activeEntry?.points || [];
              if (!activeSummary?.metrics) return null;

              return (
              <section className="docs-card bench-card">
                <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '0.6rem', marginBottom: '0.75rem' }}>
                  <h2 style={{ margin: 0 }}>
                    Benchmark Validation ({activeSummary.evaluated}/{activeSummary.total_rows} samples · {activeSummary.csv || 'Benchmark'})
                  </h2>
                  {availableSplits.length > 1 && (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                      {availableSplits.map((sp) => (
                        <button
                          key={sp.id}
                          type="button"
                          className={`btn-secondary btn-compact ${activeSplitId === sp.id ? 'active-chip' : ''}`}
                          style={activeSplitId === sp.id ? { borderColor: 'var(--apple-blue)', color: 'var(--apple-blue)', fontWeight: 600 } : undefined}
                          onClick={() => setBenchmarkSplit(sp.id)}
                        >
                          {sp.label}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <div className="bench-metrics-grid">
                  <div className="bench-metric-tile">
                    <div className="kpi-label">Pearson (PCC)</div>
                    <div className="bench-metric-val" style={{ color: 'var(--apple-blue)' }}>
                      {activeSummary.metrics.pcc.toFixed(3)}
                    </div>
                  </div>
                  <div className="bench-metric-tile">
                    <div className="kpi-label">Spearman ρ</div>
                    <div className="bench-metric-val">{activeSummary.metrics.spearman.toFixed(3)}</div>
                  </div>
                  <div className="bench-metric-tile">
                    <div className="kpi-label">RMSE (kcal/mol)</div>
                    <div className="bench-metric-val">{activeSummary.metrics.rmse.toFixed(3)}</div>
                  </div>
                  <div className="bench-metric-tile">
                    <div className="kpi-label">MAE (kcal/mol)</div>
                    <div className="bench-metric-val">{activeSummary.metrics.mae.toFixed(3)}</div>
                  </div>
                  <div className="bench-metric-tile">
                    <div className="kpi-label">R²</div>
                    <div className="bench-metric-val">{activeSummary.metrics.r2.toFixed(3)}</div>
                  </div>
                </div>

                {activeSummary.skip_reasons && Object.keys(activeSummary.skip_reasons).length > 0 && (
                  <div style={{ marginBottom: '0.85rem', fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                    <strong>Skipped rows ({activeSummary.skipped}):</strong>{' '}
                    {Object.entries(activeSummary.skip_reasons).map(([k, v]) => `${k}: ${v}`).join(' · ')}
                  </div>
                )}

                {activeSummary.calibration && (
                  <div style={{ marginBottom: '0.95rem' }}>
                    <div className="field-label" style={{ marginBottom: '0.45rem' }}>
                      <span>MC-Dropout Calibration ({activeSummary.mc_samples}× passes)</span>
                      <span className="field-hint">
                        r(σ, |err|) = {activeSummary.calibration.uncertainty_abs_error_pcc ?? 'N/A'} · ρ = {activeSummary.calibration.uncertainty_abs_error_spearman ?? 'N/A'} · 1σ cov = {Math.round((activeSummary.calibration.coverage_1sigma || 0) * 100)}%
                      </span>
                    </div>
                    <div className="bench-metrics-grid">
                      {(activeSummary.calibration.tertiles || []).map((t) => (
                        <div className="bench-metric-tile" key={t.bin}>
                          <div className="kpi-label">{t.bin} (n={t.count})</div>
                          <div className="bench-metric-val" style={{ fontSize: '0.92rem' }}>
                            MAE {t.mae.toFixed(2)} <span className="ddg-unit">σ={t.mean_std.toFixed(2)}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {activePoints.length > 0 && (() => {
                  const pts = activePoints;
                  const vals = pts.flatMap((p) => [p.true, p.pred]);
                  const minV = Math.floor(Math.min(...vals, -2));
                  const maxV = Math.ceil(Math.max(...vals, 4));
                  const span = Math.max(1, maxV - minV);
                  const w = 520;
                  const h = 250;
                  const pad = 32;
                  const toX = (v) => pad + ((v - minV) / span) * (w - 2 * pad);
                  const toY = (v) => h - pad - ((v - minV) / span) * (h - 2 * pad);
                  return (
                    <div className="parity-wrap">
                      <div className="field-label">
                        <span>Experimental vs. Predicted ΔΔG Parity Plot</span>
                        <span className="field-hint">Dashed line: ideal y = x</span>
                      </div>
                      <svg viewBox={`0 0 ${w} ${h}`} className="parity-svg" role="img" aria-label="Benchmark parity scatter plot">
                        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="rgba(60,60,67,0.22)" strokeWidth="1" />
                        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="rgba(60,60,67,0.22)" strokeWidth="1" />
                        <line
                          x1={toX(minV)}
                          y1={toY(minV)}
                          x2={toX(maxV)}
                          y2={toY(maxV)}
                          stroke="#86868b"
                          strokeDasharray="4 4"
                          strokeWidth="1.2"
                        />
                        {pts.map((pt, idx) => (
                          <circle
                            key={idx}
                            cx={toX(pt.true)}
                            cy={toY(pt.pred)}
                            r="3.2"
                            fill="#0071e3"
                            fillOpacity="0.68"
                          >
                            <title>{`${pt.pdb} ${pt.mutation}: True=${pt.true}, Pred=${pt.pred}${pt.std !== undefined ? ` (±${pt.std})` : ''}`}</title>
                          </circle>
                        ))}
                        <text x={w / 2} y={h - 6} textAnchor="middle" fontSize="10" fill="#515154">
                          Experimental ΔΔG (kcal/mol)
                        </text>
                        <text
                          x="12"
                          y={h / 2}
                          textAnchor="middle"
                          fontSize="10"
                          fill="#515154"
                          transform={`rotate(-90 12 ${h / 2})`}
                        >
                          Predicted ΔΔG
                        </text>
                      </svg>
                    </div>
                  );
                })()}
              </section>
              );
            })()}
          </div>
        </main>
      ) : page === 'architecture' ? (
        <main className="docs-page">
          <div className="arch-page-wrap">
            <ArchitectureDiagram />
          </div>
        </main>
      ) : page === 'docs' ? (
        <main className="docs-page">
          <div className="docs-grid">
            <section className="docs-card">
              <h2><HelpCircle size={17} color="#0ea5e9" /> Guided Workflow Guide</h2>
              <ul className="docs-list">
                <li><strong>Structure Selection:</strong> Pick any complex from the dropdown (344+ bundled PDBs) or upload/drop a custom <code>.pdb</code> file.</li>
                <li><strong>Chain Assignment:</strong> Toggle each detected chain between <code>Ab</code> (Antibody), <code>Ag</code> (Antigen), or <code>Off</code>—interface residues update automatically.</li>
                <li><strong>Residue Selection:</strong> Pick sites from the Antibody dropdown or click directly on any antibody residue in the 3D viewport.</li>
                <li><strong>Alanine Scan &amp; Heatmap:</strong> Toggle between ranked tables, the 20-AA interface ΔΔG heatmap, and energetic hotspot bars, and export CSV, engineered FASTA, or PyMOL scripts.</li>
                <li><strong>Developability Checks:</strong> Flags introduced unpaired Cys, N-glycosylation (<code>N-X-S/T</code>), deamidation (<code>NG/NS/NT</code>), isomerization (<code>DG/DS</code>), steric clashes/cavities (<code>ΔVol</code>), and charge shifts.</li>
              </ul>
            </section>

            <section className="docs-card">
              <h2>ΔΔG Energy Scale</h2>
              <div className="kv-table">
                <span className="kv-v" style={{ color: '#10b981' }}>{'ΔΔG < -1.0'}</span>
                <span className="kv-k" style={{ color: 'var(--text-primary)' }}>Strongly stabilizing (high-priority affinity gain)</span>
                <span className="kv-v" style={{ color: '#34d399' }}>{'-1.0 ≤ ΔΔG < -0.2'}</span>
                <span className="kv-k" style={{ color: 'var(--text-primary)' }}>Stabilizing candidate</span>
                <span className="kv-v" style={{ color: '#94a3b8' }}>{'-0.2 ≤ ΔΔG ≤ 0.2'}</span>
                <span className="kv-k" style={{ color: 'var(--text-primary)' }}>Neutral / minimal affinity impact</span>
                <span className="kv-v" style={{ color: '#fb7185' }}>{'0.2 < ΔΔG ≤ 1.0'}</span>
                <span className="kv-k" style={{ color: 'var(--text-primary)' }}>Mildly destabilizing</span>
                <span className="kv-v" style={{ color: '#f43f5e' }}>{'ΔΔG > 1.0'}</span>
                <span className="kv-k" style={{ color: 'var(--text-primary)' }}>Strongly destabilizing (binding hotspot in Ala scan)</span>
              </div>
            </section>
          </div>
        </main>
      ) : (
        <main className="workbench">
          {/* Left Inspector Rail */}
          <aside className="inspector-rail">
            <div
              className={`rail-section ${dragOver ? 'drag-active' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDropPdb}
            >
              <div className="section-header">
                <span className="section-title"><Layers size={13} /> Complex Structure</span>
                <div style={{ display: 'flex', gap: '0.35rem' }}>
                  <button
                    className="mini-btn"
                    onClick={handleSwapChains}
                    disabled={inspecting || !structureMeta}
                    title="Swap Antibody and Antigen chain roles"
                  >
                    <ArrowLeftRight size={11} /> Swap
                  </button>
                  <button
                    className="mini-btn"
                    onClick={() => loadPdb(pdbFile)}
                    title="Reload structure in 3D viewport"
                  >
                    Reload
                  </button>
                </div>
              </div>

              {/* Select PDB dropdown + Upload */}
              <div className="field-group">
                <label className="field-label">
                  PDB Complex
                  <span className="field-hint">
                    {inspecting ? 'Inspecting...' : `${structures.length || 1} available · drop .pdb`}
                  </span>
                </label>
                <div className="file-picker-row">
                  <select
                    className="select-control"
                    value={pdbFile}
                    onChange={(e) => handleSelectStructure(e.target.value)}
                    disabled={loading || inspecting}
                  >
                    {featuredStructures.length > 0 ? (
                      <>
                        <optgroup label="Featured & Uploaded">
                          {featuredStructures.map((s) => (
                            <option key={s.filename} value={s.filename}>
                              {s.filename}
                              {s.preset_chains ? ` (${s.preset_chains})` : ''}
                            </option>
                          ))}
                        </optgroup>
                        {libraryStructures.length > 0 && (
                          <optgroup label={`Benchmark Library (${libraryStructures.length})`}>
                            {libraryStructures.map((s) => (
                              <option key={s.filename} value={s.filename}>
                                {s.filename}
                                {s.preset_chains ? ` (${s.preset_chains})` : ''}
                              </option>
                            ))}
                          </optgroup>
                        )}
                      </>
                    ) : (
                      <option value={pdbFile}>{pdbFile}</option>
                    )}
                  </select>
                  <input
                    type="file"
                    accept=".pdb"
                    ref={fileInputRef}
                    style={{ display: 'none' }}
                    onChange={handleFileUpload}
                  />
                  <button
                    className="btn-secondary btn-compact"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={loading}
                    title="Upload custom .pdb file"
                  >
                    <Upload size={14} strokeWidth={1.8} />
                  </button>
                </div>
                <div className="file-picker-row" style={{ marginTop: '0.45rem' }}>
                  <input
                    type="text"
                    className="text-input mono"
                    value={rcsbId}
                    onChange={(e) => setRcsbId(e.target.value.toUpperCase())}
                    onKeyDown={(e) => e.key === 'Enter' && handleFetchRcsb()}
                    placeholder="Fetch RCSB ID (e.g. 1CZ8)"
                    maxLength={4}
                    disabled={loading || inspecting}
                    aria-label="RCSB PDB ID"
                  />
                  <button
                    type="button"
                    className="btn-secondary btn-compact"
                    onClick={handleFetchRcsb}
                    disabled={loading || inspecting || rcsbId.trim().length !== 4}
                    title="Download PDB from RCSB"
                  >
                    <Download size={14} strokeWidth={1.8} />
                  </button>
                </div>
              </div>

              {/* Interactive Chain Role Picker */}
              <div className="field-group">
                <label className="field-label">
                  Chain Assignment
                  <span className="field-hint">
                    {structureMeta?.interface_positions
                      ? `${structureMeta.interface_positions.length} interface sites`
                      : chainsStr}
                  </span>
                </label>
                <div className="chain-role-list">
                  {(structureMeta?.chains || []).map((ch) => {
                    const role = chainRoles[ch.id] || 'off';
                    return (
                      <div className="chain-role-row" key={ch.id}>
                        <div className="chain-id-meta">
                          <span className={`chain-badge ${role}`}>{ch.id}</span>
                          <span className="chain-res-count">{ch.residue_count} aa</span>
                        </div>
                        <div className="role-toggle-group" role="group" aria-label={`Chain ${ch.id} role`}>
                          <button
                            type="button"
                            className={`role-btn ${role === 'ab' ? 'ab-active' : ''}`}
                            onClick={() => handleChainRoleChange(ch.id, 'ab')}
                          >
                            Ab
                          </button>
                          <button
                            type="button"
                            className={`role-btn ${role === 'ag' ? 'ag-active' : ''}`}
                            onClick={() => handleChainRoleChange(ch.id, 'ag')}
                          >
                            Ag
                          </button>
                          <button
                            type="button"
                            className={`role-btn ${role === 'off' ? 'off-active' : ''}`}
                            onClick={() => handleChainRoleChange(ch.id, 'off')}
                          >
                            Off
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="rail-section">
              <div className="section-header">
                <span className="section-title"><SlidersHorizontal size={13} /> Assay Mode</span>
              </div>

              <div className="segmented-control">
                <button
                  className={`segment-btn ${workflowMode === 'single' ? 'active' : ''}`}
                  onClick={() => openPage('workbench', 'single')}
                >
                  Single
                </button>
                <button
                  className={`segment-btn ${workflowMode === 'multi' ? 'active' : ''}`}
                  onClick={() => openPage('workbench', 'multi')}
                >
                  Combo
                </button>
                <button
                  className={`segment-btn ${workflowMode === 'screen' ? 'active' : ''}`}
                  onClick={() => openPage('workbench', 'screen')}
                >
                  Screen
                </button>
                <button
                  className={`segment-btn ${workflowMode === 'alanine' ? 'active' : ''}`}
                  onClick={() => openPage('workbench', 'alanine')}
                >
                  Ala Scan
                </button>
              </div>

              {workflowMode === 'single' && (
                <div className="field-group">
                  <label className="field-label">
                    Target Antibody Residue
                    <span className="field-hint">{antibodyResidueOptions.iface?.length || 0} interface</span>
                  </label>
                  <select
                    className="select-control"
                    value={singlePos}
                    onChange={(e) => {
                      const val = e.target.value;
                      setSinglePos(val);
                      setSelectedExplanation(null);
                      const sel = parsePosKey(val);
                      if (sel && viewerRef.current) {
                        const atoms = viewerRef.current.selectedAtoms(sel);
                        if (atoms && atoms.length > 0) {
                          viewerRef.current.zoomTo(sel, 250);
                        }
                      }
                    }}
                    disabled={antibodyResidueOptions.all?.length === 0}
                  >
                    {antibodyResidueOptions.iface?.length > 0 && (
                      <optgroup label="Interface Residues (≤ 5.0 Å)">
                        {antibodyResidueOptions.iface.map((opt) => (
                          <option key={opt.key} value={opt.key}>
                            {opt.label}
                          </option>
                        ))}
                      </optgroup>
                    )}
                    {antibodyResidueOptions.nonIface?.length > 0 && (
                      <optgroup label="Other Antibody Residues">
                        {antibodyResidueOptions.nonIface.map((opt) => (
                          <option key={opt.key} value={opt.key}>
                            {opt.label}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                </div>
              )}

              {workflowMode === 'multi' && (
                <>
                  <div className="field-group">
                    <label className="field-label">
                      Selected Positions
                      <span className="field-hint">
                        {multiPositions.length}/{MAX_COMBO_POS} sites (min {MIN_COMBO_POS}, max {MAX_COMBO_POS})
                      </span>
                    </label>
                    <div className="chip-basket">
                      {multiPositions.map((pos) => (
                        <span className="pos-chip" key={pos}>
                          {pos}
                          <button
                            type="button"
                            onClick={() => {
                              setMultiPositions((prev) => prev.filter((p) => p !== pos));
                              setSelectedExplanation(null);
                            }}
                            aria-label={`Remove ${pos}`}
                          >
                            <X size={11} />
                          </button>
                        </span>
                      ))}
                    </div>
                    <div className="file-picker-row">
                      <select
                        className="select-control"
                        value={comboAddPos}
                        disabled={multiPositions.length >= MAX_COMBO_POS}
                        onChange={(e) => {
                          const val = e.target.value;
                          if (val && !multiPositions.includes(val) && multiPositions.length < MAX_COMBO_POS) {
                            setMultiPositions((prev) =>
                              prev.length >= MAX_COMBO_POS || prev.includes(val) ? prev : [...prev, val]
                            );
                            setSelectedExplanation(null);
                          }
                          setComboAddPos('');
                        }}
                      >
                        <option value="">
                          {multiPositions.length >= MAX_COMBO_POS
                            ? `Max ${MAX_COMBO_POS} positions reached`
                            : '+ Add antibody residue...'}
                        </option>
                        {antibodyResidueOptions.iface?.length > 0 && (
                          <optgroup label="Interface Residues (≤ 5.0 Å)">
                            {antibodyResidueOptions.iface
                              .filter((o) => !multiPositions.includes(o.key))
                              .map((opt) => (
                                <option key={opt.key} value={opt.key}>
                                  {opt.label}
                                </option>
                              ))}
                          </optgroup>
                        )}
                        {antibodyResidueOptions.nonIface?.length > 0 && (
                          <optgroup label="Other Antibody Residues">
                            {antibodyResidueOptions.nonIface
                              .filter((o) => !multiPositions.includes(o.key))
                              .map((opt) => (
                                <option key={opt.key} value={opt.key}>
                                  {opt.label}
                                </option>
                              ))}
                          </optgroup>
                        )}
                      </select>
                      <button
                        type="button"
                        className="btn-secondary btn-compact"
                        disabled={
                          multiPositions.length >= MAX_COMBO_POS ||
                          !(antibodyResidueOptions.all?.some((o) => !multiPositions.includes(o.key)))
                        }
                        onClick={() => {
                          const next = antibodyResidueOptions.all?.find((o) => !multiPositions.includes(o.key));
                          if (next && multiPositions.length < MAX_COMBO_POS) {
                            setMultiPositions((prev) =>
                              prev.length >= MAX_COMBO_POS || prev.includes(next.key) ? prev : [...prev, next.key]
                            );
                            setSelectedExplanation(null);
                          }
                        }}
                        title={
                          multiPositions.length >= MAX_COMBO_POS
                            ? `Maximum ${MAX_COMBO_POS} positions in Combo mode`
                            : 'Add next interface residue'
                        }
                      >
                        <Plus size={14} strokeWidth={1.8} />
                      </button>
                    </div>
                    {multiPositions.length < MIN_COMBO_POS && (
                      <div style={{ fontSize: '0.74rem', color: 'var(--warning, #d97706)', marginTop: '0.35rem' }}>
                        Select at least {MIN_COMBO_POS} positions to run Combo mode (max {MAX_COMBO_POS}).
                      </div>
                    )}
                  </div>

                  <div className="field-group">
                    <label className="field-label">
                      Top-K per site{' '}
                      <span className="field-hint">
                        Cartesian ({multiPositions.length > 0 ? Math.pow(topK, multiPositions.length) : 0} combos)
                      </span>
                    </label>
                    <div className="topk-pills">
                      {[2, 3, 4].map((k) => (
                        <button
                          key={k}
                          className={`topk-pill ${topK === k ? 'active' : ''}`}
                          onClick={() => setTopK(k)}
                        >
                          k = {k}
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              )}

              {workflowMode === 'screen' && (
                <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '0.65rem' }}>
                  Exhaustively scores all 19 substitutions across{' '}
                  <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                    {structureMeta?.interface_positions?.length ?? 'all'}
                  </span>{' '}
                  antibody residues within <span className="mono">5.0 Å</span> of the antigen.
                </p>
              )}

              {workflowMode === 'alanine' && (
                <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '0.65rem' }}>
                  Mutates every interface antibody residue to Alanine to rank energetic binding hotspots (highest ΔΔG first).
                </p>
              )}

              <div className="toggle-row" onClick={() => setUseUncertainty((u) => !u)}>
                <span>Estimate ±σ uncertainty (5× MC Dropout)</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={useUncertainty}
                  className={`apple-switch ${useUncertainty ? 'checked' : ''}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setUseUncertainty((u) => !u);
                  }}
                >
                  <span className="apple-switch-knob" />
                </button>
              </div>

              <button
                className="btn-primary btn-full"
                onClick={handleRunAnalysis}
                disabled={
                  loading ||
                  (workflowMode === 'multi' &&
                    (multiPositions.length < MIN_COMBO_POS || multiPositions.length > MAX_COMBO_POS))
                }
              >
                {loading ? <Activity className="animate-spin" size={15} /> : <Search size={15} />}
                {loading
                  ? workflowMode === 'screen'
                    ? 'Screening Interface...'
                    : workflowMode === 'alanine'
                    ? 'Running Alanine Scan...'
                    : 'Running Inference...'
                  : workflowMode === 'screen'
                  ? 'Run Global Interface Screen'
                  : workflowMode === 'alanine'
                  ? 'Run Interface Alanine Scan'
                  : 'Predict ΔΔG Candidates'}
              </button>

              {screenProgress && (
                <div className="progress-box">
                  <div className="progress-meta">
                    <span>
                      Scanning {screenProgress.current_residue ? <strong className="mono">{screenProgress.current_residue}</strong> : 'interface'}
                    </span>
                    <span className="mono">
                      {screenProgress.done}/{screenProgress.total} ({screenProgress.total > 0 ? Math.round((screenProgress.done / screenProgress.total) * 100) : 0}%)
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${screenProgress.total > 0 ? Math.round((screenProgress.done / screenProgress.total) * 100) : 0}%`,
                      }}
                    />
                  </div>
                </div>
              )}
            </div>
          </aside>

          {/* Dedicated Full-Height Results Panel */}
          <section ref={resultsRef} className={`results-rail ${resultsExpanded ? 'expanded' : ''}`}>
            <div className="results-pane">
              {summaryKpis && (
                <div className="kpi-strip">
                  <div className="kpi-tile">
                    <div className="kpi-label">Best ΔΔG</div>
                    <div className="kpi-val" style={{ color: summaryKpis.best < 0 ? 'var(--apple-green)' : 'var(--apple-red)' }}>
                      {summaryKpis.best > 0 ? `+${summaryKpis.best.toFixed(2)}` : summaryKpis.best.toFixed(2)}
                    </div>
                  </div>
                  <div className="kpi-tile">
                    <div className="kpi-label">Stabilizing</div>
                    <div className="kpi-val">{summaryKpis.stabilizingCount}</div>
                  </div>
                  <div className="kpi-tile">
                    <div className="kpi-label">Low-Risk</div>
                    <div className="kpi-val">{summaryKpis.safeCount}</div>
                  </div>
                </div>
              )}

              <div className="results-toolbar">
                <div className="toolbar-row">
                  <div className="results-meta">
                    <span>Candidates</span>
                    <span className="count-badge">{activeRows.length}</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                    {runHistory.length > 0 && (
                      <select
                        className="history-select"
                        value=""
                        onChange={(e) => e.target.value && handleLoadHistoryRun(e.target.value)}
                        title="Restore a previous run from this session"
                      >
                        <option value="">History ({runHistory.length})</option>
                        {runHistory.map((h) => (
                          <option key={h.id} value={h.id}>
                            {h.label}
                          </option>
                        ))}
                      </select>
                    )}
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => setResultsExpanded((v) => !v)}
                      title={resultsExpanded ? 'Compact results panel' : 'Expand results panel'}
                    >
                      {resultsExpanded ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
                      {resultsExpanded ? 'Compact' : 'Expand'}
                    </button>
                  </div>
                </div>

                <div className="toolbar-row">
                  <div className="toolbar-actions">
                    <button
                      className={`mini-btn ${onlyStabilizing ? 'active' : ''}`}
                      onClick={() => setOnlyStabilizing((v) => !v)}
                      title="Filter to stabilizing mutations (ΔΔG < -0.2)"
                    >
                      <Filter size={11} /> &lt;-0.2
                    </button>
                    <button
                      className={`mini-btn ${onlyLowRisk ? 'active' : ''}`}
                      onClick={() => setOnlyLowRisk((v) => !v)}
                      title="Filter to low developability-liability mutations"
                    >
                      <ShieldCheck size={11} /> Safe
                    </button>
                    <button
                      className="mini-btn"
                      onClick={() => setSortBy((s) => (s === 'ddg' ? 'pos' : 'ddg'))}
                      title="Toggle sort order between ΔΔG and residue position"
                    >
                      <ArrowUpDown size={11} /> {sortBy === 'ddg' ? 'ΔΔG' : 'Pos'}
                    </button>
                  </div>

                  {(workflowMode === 'screen' || workflowMode === 'alanine') && activeRows.length > 0 && (
                    <div className="toolbar-actions" style={{ marginRight: 'auto' }}>
                      <button
                        type="button"
                        className={`mini-btn ${resultsView === 'table' ? 'active' : ''}`}
                        onClick={() => setResultsView('table')}
                        title="Ranked candidate table"
                      >
                        <Table size={11} /> Table
                      </button>
                      <button
                        type="button"
                        className={`mini-btn ${resultsView === 'visual' ? 'active' : ''}`}
                        onClick={() => setResultsView('visual')}
                        title={workflowMode === 'screen' ? 'Residue × 20-AA ΔΔG heatmap' : 'Interface hotspot chart'}
                      >
                        {workflowMode === 'screen' ? <LayoutGrid size={11} /> : <BarChart2 size={11} />}
                        {workflowMode === 'screen' ? 'Heatmap' : 'Hotspots'}
                      </button>
                    </div>
                  )}

                  <div className="export-actions">
                    <button
                      className="mini-btn accent-btn"
                      onClick={handleExportCsv}
                      disabled={activeRows.length === 0}
                      title="Download visible results as CSV"
                    >
                      <Download size={11} /> CSV
                    </button>
                    <button
                      className="mini-btn"
                      onClick={handleExportFasta}
                      disabled={activeRows.length === 0}
                      title="Export engineered antibody FASTA for selected or top candidate"
                    >
                      <FileText size={11} /> FASTA
                    </button>
                    <button
                      className="mini-btn"
                      onClick={handleExportPyml}
                      disabled={activeRows.length === 0}
                      title="Export PyMOL (.pml) script for selected or top candidate"
                    >
                      <Terminal size={11} /> PyMOL
                    </button>
                  </div>
                </div>
              </div>

              <div className="table-scroll" tabIndex={0} onKeyDown={handleTableKeyDown}>
                {activeRows.length === 0 ? (
                  <div className="empty-state">
                    <Layers size={22} color="#475569" />
                    <span>
                      {loading
                        ? 'Computing graph features and ΔΔG predictions...'
                        : 'Select a target residue (or click the 3D antibody) and run an analysis.'}
                    </span>
                  </div>
                ) : resultsView === 'visual' && workflowMode === 'screen' && heatmapGrid ? (
                  <div className="heatmap-wrap">
                    <div className="heatmap-legend">
                      <span>Stabilizing (&lt; -0.5)</span>
                      <span className="heatmap-grad" />
                      <span>Destabilizing (&gt; +1.0)</span>
                    </div>
                    <table className="heatmap-table">
                      <thead>
                        <tr>
                          <th>Pos</th>
                          {AA_ORDER.map((aa) => (
                            <th key={aa}>{aa}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {heatmapGrid.map((row) => (
                          <tr key={row.posKey}>
                            <td className="heatmap-pos">{row.posKey}</td>
                            {AA_ORDER.map((aa) => {
                              if (aa === row.wt) {
                                return (
                                  <td key={aa} className="heatmap-wt" title={`${row.posKey} wild-type (${aa})`}>
                                    ·
                                  </td>
                                );
                              }
                              const cell = row.cells[aa];
                              if (!cell) {
                                return <td key={aa} className="heatmap-empty" />;
                              }
                              const intensity = Math.min(0.85, Math.max(0.14, Math.abs(cell.ddg) / 2.2));
                              const bg =
                                cell.ddg < -0.2
                                  ? `rgba(52, 199, 89, ${intensity})`
                                  : cell.ddg > 0.2
                                  ? `rgba(255, 59, 48, ${intensity})`
                                  : 'rgba(148, 163, 184, 0.16)';
                              const isSel = selectedExplanation?.mutationStr === cell.mutation;
                              return (
                                <td
                                  key={aa}
                                  className={`heatmap-cell ${isSel ? 'selected' : ''}`}
                                  style={{ background: bg }}
                                  onClick={() => highlightMutation(cell.mutation)}
                                  title={`${cell.mutation}: ${cell.ddg > 0 ? '+' : ''}${cell.ddg.toFixed(2)} kcal/mol`}
                                >
                                  {cell.ddg > 0 ? `+${cell.ddg.toFixed(1)}` : cell.ddg.toFixed(1)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : resultsView === 'visual' && workflowMode === 'alanine' ? (
                  <div className="hotspot-chart">
                    {activeRows.map((r) => {
                      const pct = Math.min(100, Math.round((Math.abs(r.ddg) / maxAbsDdg) * 100));
                      const isHotspot = r.ddg > 0.5;
                      const isGain = r.ddg < -0.2;
                      const isSel = selectedExplanation?.mutationStr === r.mutation;
                      return (
                        <button
                          type="button"
                          key={r.mutation}
                          className={`hotspot-row ${isSel ? 'selected' : ''}`}
                          onClick={() => highlightMutation(r.mutation)}
                          title={`Click to inspect ${r.mutation} on 3D viewer`}
                        >
                          <span className="hotspot-mut mono">{r.position || r.mutation}</span>
                          <span className="hotspot-track">
                            <span
                              className="hotspot-fill"
                              style={{
                                width: `${pct}%`,
                                background: isGain
                                  ? 'var(--apple-green-vivid)'
                                  : isHotspot
                                  ? 'var(--apple-red-vivid)'
                                  : '#f59e0b',
                              }}
                            />
                          </span>
                          <span
                            className="hotspot-val mono"
                            style={{ color: isGain ? 'var(--apple-green)' : 'var(--apple-red)' }}
                          >
                            {r.ddg > 0 ? `+${r.ddg.toFixed(2)}` : r.ddg.toFixed(2)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th style={{ width: '34px' }}>#</th>
                        <th>Mutation</th>
                        {resultsExpanded && <th style={{ width: '115px' }}>Effect</th>}
                        <th style={{ width: '64px', textAlign: 'right' }}>Score</th>
                        <th style={{ width: '82px', textAlign: 'right' }}>ΔΔG</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeRows.map((r, i) => {
                        const isNeg = r.ddg < 0;
                        const pct = Math.min(100, Math.round((Math.abs(r.ddg) / maxAbsDdg) * 100));
                        const isSelected = selectedExplanation?.mutationStr === r.mutation;
                        const risk = r.developability?.risk_level;
                        const interp = getInterpretation(r.ddg);
                        return (
                          <tr
                            key={`${r.mutation}-${i}`}
                            onClick={() => highlightMutation(r.mutation)}
                            className={isSelected ? 'selected' : ''}
                          >
                            <td className="rank-cell">{i + 1}</td>
                            <td className="mut-cell">
                              {r.mutation}
                              {risk && risk !== 'low' && (
                                <span
                                  className={`risk-pill risk-${risk}`}
                                  title={(r.developability?.flags || []).join('; ')}
                                >
                                  {risk}
                                </span>
                              )}
                              {r.position && <span className="pos-sub">{r.position}</span>}
                            </td>
                            {resultsExpanded && (
                              <td>
                                <span
                                  className="interp-badge"
                                  style={{ color: interp.color, background: interp.bg, fontSize: '0.66rem', padding: '0.14rem 0.45rem' }}
                                >
                                  {interp.label}
                                </span>
                              </td>
                            )}
                            <td style={{ textAlign: 'right' }}>
                              <span className="ddg-bar-wrap">
                                <span
                                  className="ddg-bar-fill"
                                  style={{
                                    display: 'block',
                                    width: `${pct}%`,
                                    background: isNeg ? 'var(--apple-green-vivid)' : 'var(--apple-red-vivid)',
                                  }}
                                />
                              </span>
                            </td>
                            <td
                              className="ddg-cell"
                              style={{ color: isNeg ? 'var(--apple-green)' : 'var(--apple-red)' }}
                            >
                              {r.ddg > 0 ? `+${r.ddg.toFixed(2)}` : r.ddg.toFixed(2)}
                              {r.ddg_std !== undefined && (
                                <span className="ddg-std">± {r.ddg_std.toFixed(2)}</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
          </section>

          {/* Right 3D Structural Viewport */}
          <div className="viewport-wrapper">
          <section className={`viewport-stage ${studioLight ? 'studio-light' : ''}`}>
            <div className="viewer-canvas" ref={containerRef} />

            {/* Top-left HUD */}
            <div className={`hud-top-left ${selectedExplanation ? 'with-popover' : ''}`}>
              <div className="hud-title-row">
                <span className="mono">{pdbFile}</span>
                <span style={{ color: 'var(--text-muted)' }}>·</span>
                <span style={{ color: 'var(--text-secondary)', fontWeight: 400 }}>
                  Click Ab residue in 3D to select · ↑/↓ keys to step results
                </span>
              </div>
              {colorMode === 'chain' && (
                <div className="chain-legend">
                  <span className="legend-item">
                    <span className="swatch" style={{ background: '#60a5fa' }} />
                    Antibody ({abChains.join('') || '—'})
                  </span>
                  <span className="legend-item">
                    <span className="swatch" style={{ background: '#f59e0b' }} />
                    Antigen ({agChains.join('') || '—'})
                  </span>
                  <span className="legend-item">
                    <span className="swatch" style={{ background: '#34c759' }} />
                    Mutant
                  </span>
                </div>
              )}
            </div>

            {/* Top-right Mutation Inspector */}
            {selectedExplanation && (
              <div className="inspector-popover">
                <div className="popover-head">
                  <div>
                    <div style={{ fontSize: '0.67rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-muted)' }}>
                      Mutation Inspector
                    </div>
                    <div className="popover-mut-code">{selectedExplanation.mutationStr}</div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.2rem' }}>
                    <button
                      className="icon-btn"
                      onClick={() => handleCopyMutation(selectedExplanation.mutationStr)}
                      title="Copy mutation string"
                    >
                      {copiedMut ? <Check size={14} color="#10b981" /> : <Copy size={14} />}
                    </button>
                    <button
                      className="icon-btn"
                      onClick={() => setSelectedExplanation(null)}
                      title="Close inspector"
                    >
                      <X size={15} />
                    </button>
                  </div>
                </div>

                <div className="popover-ddg-row">
                  <div
                    className="ddg-hero"
                    style={{
                      color:
                        selectedExplanation.ddg < -0.2
                          ? 'var(--apple-green)'
                          : selectedExplanation.ddg > 0.2
                          ? 'var(--apple-red)'
                          : 'var(--text-secondary)',
                    }}
                  >
                    {selectedExplanation.ddg !== undefined
                      ? `${selectedExplanation.ddg > 0 ? '+' : ''}${selectedExplanation.ddg.toFixed(2)}`
                      : '—'}
                    {selectedExplanation.ddg_std !== undefined && (
                      <span className="ddg-unit">± {selectedExplanation.ddg_std.toFixed(2)}</span>
                    )}
                    <span className="ddg-unit">kcal/mol</span>
                  </div>
                  <span
                    className="interp-badge"
                    style={{ color: selectedInterp.color, background: selectedInterp.bg }}
                  >
                    {selectedInterp.label}
                  </span>
                </div>

                {selectedExplanation.contexts.map((ctx, idx) => (
                  <div className="context-card" key={idx}>
                    <div className="context-card-head">
                      <span>
                        {ctx.chain || ''}:{ctx.position}{ctx.icode || ''} ({ctx.original_residue} → {ctx.new_residue})
                      </span>
                      <span className={ctx.is_interface ? 'tag-yes' : 'tag-no'}>
                        {ctx.is_interface ? 'Interface ≤5 Å' : 'Non-interface'}
                      </span>
                    </div>

                    <div className="telemetry-grid">
                      <span className="telemetry-key">Min distance to antigen</span>
                      <span className="telemetry-val">
                        {ctx.distance_to_antigen !== null ? `${ctx.distance_to_antigen} Å` : 'N/A'}
                      </span>
                      <span className="telemetry-key">Charge shift (Δq)</span>
                      <span className="telemetry-val">
                        {ctx.developability
                          ? `${ctx.developability.delta_charge > 0 ? '+' : ''}${ctx.developability.delta_charge}`
                          : '0.0'}
                      </span>
                      <span className="telemetry-key">Developability</span>
                      <span className="telemetry-val">
                        <span className={`risk-pill risk-${ctx.developability?.risk_level || 'low'}`}>
                          {ctx.developability?.risk_level || 'low'}
                        </span>
                      </span>
                    </div>

                    {ctx.developability?.flags?.length > 0 && (
                      <div style={{ marginTop: '0.45rem', fontSize: '0.72rem', color: '#fbbf24' }}>
                        {ctx.developability.flags.join(' · ')}
                      </div>
                    )}

                    {ctx.partner_contacts?.length > 0 && (
                      <div style={{ marginTop: '0.5rem' }}>
                        <div style={{ fontSize: '0.67rem', color: 'var(--text-muted)', marginBottom: '0.25rem' }}>
                          Partner contacts (≤5.0 Å · click to focus)
                        </div>
                        <div className="neighbor-chips" style={{ marginTop: 0 }}>
                          {ctx.partner_contacts.map((pc, pi) => (
                            <button
                              type="button"
                              className="contact-chip"
                              key={pi}
                              onClick={() => focusContactPair(ctx.chain, ctx.position, pc.chain, pc.position)}
                              title={`Zoom to ${ctx.chain}:${ctx.position} ↔ ${pc.chain}:${pc.position}`}
                            >
                              {pc.residue}{pc.chain}{pc.position} ({pc.distance}Å)
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {ctx.neighborhood?.length > 0 && (
                      <div style={{ marginTop: '0.5rem' }}>
                        <div style={{ fontSize: '0.67rem', color: 'var(--text-muted)', marginBottom: '0.25rem' }}>
                          Local sequence window
                        </div>
                        <div className="neighbor-chips" style={{ marginTop: 0 }}>
                          {ctx.neighborhood.map((n, ni) => (
                            <span className="neighbor-chip" key={ni}>
                              {n}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Bottom Viewport Dock */}
            <div className="viewer-dock">
              <button
                className={`dock-btn ${repStyle === 'cartoon' ? 'active' : ''}`}
                onClick={() => setRepStyle('cartoon')}
              >
                Cartoon
              </button>
              <button
                className={`dock-btn ${repStyle === 'stick' ? 'active' : ''}`}
                onClick={() => setRepStyle('stick')}
              >
                Sticks
              </button>
              <button
                className={`dock-btn ${repStyle === 'surface' ? 'active' : ''}`}
                onClick={() => setRepStyle('surface')}
              >
                Surface
              </button>

              <span className="dock-sep" />

              <button
                className={`dock-btn ${colorMode === 'chain' ? 'active' : ''}`}
                onClick={() => setColorMode((m) => (m === 'chain' ? 'spectrum' : 'chain'))}
                title="Toggle between Antibody/Antigen chain coloring and rainbow spectrum"
              >
                {colorMode === 'chain' ? 'By Chain' : 'Spectrum'}
              </button>

              <button
                className={`dock-btn ${showInterfaceFootprint ? 'active' : ''}`}
                onClick={() => setShowInterfaceFootprint((s) => !s)}
                title="Show all antibody interface residues (≤ 5.0 Å)"
              >
                Interface
              </button>

              <button
                className={`dock-btn ${showContacts ? 'active' : ''}`}
                onClick={() => setShowContacts((s) => !s)}
                title="Highlight contacting partner residues in 3D"
              >
                Contacts
              </button>

              <button
                className={`dock-btn ${isSpinning ? 'active' : ''}`}
                onClick={() => setIsSpinning((s) => !s)}
                title="Toggle 3D rotation"
              >
                <RotateCw size={13} strokeWidth={1.8} /> Spin
              </button>

              <button
                className="dock-btn"
                onClick={() => setStudioLight((v) => !v)}
                title="Toggle light/dark 3D studio backdrop"
              >
                {studioLight ? <Moon size={13} strokeWidth={1.8} /> : <Sun size={13} strokeWidth={1.8} />}
              </button>

              <button
                className="dock-btn"
                onClick={() => {
                  viewerRef.current?.zoomTo();
                  viewerRef.current?.render();
                }}
                title="Reset camera zoom"
              >
                <Maximize2 size={13} strokeWidth={1.8} /> Reset
              </button>
            </div>
          </section>
          </div>
        </main>
      )}
    </div>
  );
}

export default App;
