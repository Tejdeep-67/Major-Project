import { useState, useEffect, useMemo } from 'react';
import { useSearchParams, Link } from 'react-router-dom';
import {
  LineChart as LineChartIcon,
  AlertCircle,
  Loader2,
  Info,
  Download,
  Activity,
  TrendingDown,
  Cpu,
  Wand2,
  ArrowRight,
  HelpCircle,
} from 'lucide-react';
import { apiClient } from '../api/client';
import type { ResearchRunResult, ExperimentResult } from '../types';
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';

interface StrategyComparisonResult {
  pairLabel: string;
  strategy_1: string;
  strategy_2: string;
  test_statistic?: number;
  p_value?: number;
  significant?: boolean;
  effect_size?: string;
  status: string;
  error_message?: string;
}

const MODE_CARDS = [
  {
    id: 'severity' as const,
    title: '1. Severity Impact Curve',
    question: 'How sharply does model performance drop as corruption worsens from Low (10%) to High (50%)?',
    icon: TrendingDown,
    requires: '2+ runs with the same Dataset, DQ Problem, Remediation, and Model at different severities',
  },
  {
    id: 'model' as const,
    title: '2. Classifier Robustness',
    question: 'Which ML algorithm (LR, Decision Tree, Random Forest, SVM, XGBoost) handles this defect best?',
    icon: Cpu,
    requires: '2+ runs with the same Dataset, DQ Problem, Severity, and Remediation across different models',
  },
  {
    id: 'remediation' as const,
    title: '3. Remediation Effectiveness',
    question: 'Which cleaning strategy recovers the most accuracy, and is the difference statistically significant?',
    icon: Wand2,
    requires: '2+ runs with the same Dataset, DQ Problem, Severity, and Model using different cleaning strategies',
  },
];

const METRIC_LABELS: Record<string, string> = {
  accuracy: 'Accuracy',
  f1_score: 'F1 Score',
  precision: 'Precision',
  recall: 'Recall',
  roc_auc: 'ROC-AUC',
};

export default function ComparePage() {
  const [searchParams] = useSearchParams();
  const initialModeParam = searchParams.get('mode');
  const validInitialMode =
    initialModeParam === 'severity' || initialModeParam === 'model' || initialModeParam === 'remediation'
      ? initialModeParam
      : 'severity';

  const [runs, setRuns] = useState<ResearchRunResult[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [compareMode, setCompareMode] = useState<'severity' | 'model' | 'remediation'>(validInitialMode);
  const [metric, setMetric] = useState<string>('f1_score');

  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [selectedProblem, setSelectedProblem] = useState<string>('');
  const [selectedSeverity, setSelectedSeverity] = useState<string>('');
  const [selectedRemediation, setSelectedRemediation] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>('');

  const [strategyComparisons, setStrategyComparisons] = useState<StrategyComparisonResult[]>([]);
  const [isComparingStats, setIsComparingStats] = useState(false);

  useEffect(() => {
    const modeParam = searchParams.get('mode');
    if (modeParam === 'severity' || modeParam === 'model' || modeParam === 'remediation') {
      setCompareMode(modeParam);
    }
  }, [searchParams]);

  useEffect(() => {
    const fetchAllData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const listRes = await apiClient.get('/experiments');
        const ids = listRes.data.map((r: any) => r.research_run_id);

        const detailsPromises = ids.map((id: string) => apiClient.get(`/experiments/${id}`));
        const detailsResponses = await Promise.all(detailsPromises);

        const adaptExperiment = (exp: any): ExperimentResult | null => {
          if (!exp) return null;
          if (exp.ml_evaluation) return exp;
          return {
            ...exp,
            ml_evaluation: { metrics: exp.evaluation_metrics || {} },
            corruption_metadata: exp.corruption_parameters || {},
            remediation_metadata: exp.remediation_parameters || {},
          } as ExperimentResult;
        };

        const detailedRuns = detailsResponses.map((res) => {
          const r = res.data;
          return {
            ...r,
            baseline: adaptExperiment(r.baseline),
            corrupted: adaptExperiment(r.corrupted),
            remediated: adaptExperiment(r.remediated),
          } as ResearchRunResult;
        });

        const successRuns = detailedRuns.filter(
          (r) =>
            (r.experiment_status === 'SUCCESS' || (r as any).status === 'SUCCESS') &&
            r.run_mode !== 'direct' &&
            r.baseline !== null
        );
        setRuns(successRuns);

        if (successRuns.length > 0) {
          setSelectedDataset(successRuns[0].dataset_name);
          setSelectedProblem(successRuns[0].corruption_type);
          setSelectedSeverity(successRuns[0].corruption_severity.toString());
          setSelectedRemediation(successRuns[0].remediation_strategy);
          setSelectedModel(successRuns[0].model_name);
        }
      } catch (err: any) {
        console.error(err);
        setError(err.message || 'Failed to load comparison data.');
      } finally {
        setIsLoading(false);
      }
    };
    fetchAllData();
  }, []);

  const datasets = useMemo(() => Array.from(new Set(runs.map((r) => r.dataset_name))), [runs]);
  const datasetRuns = useMemo(() => runs.filter((r) => r.dataset_name === selectedDataset), [runs, selectedDataset]);
  const problems = useMemo(() => Array.from(new Set(datasetRuns.map((r) => r.corruption_type))), [datasetRuns]);

  useEffect(() => {
    if (problems.length > 0 && !problems.includes(selectedProblem)) {
      setSelectedProblem(problems[0]);
    }
  }, [problems, selectedProblem]);

  const getAvailableOptions = (dimension: 'severity' | 'model' | 'remediation') => {
    let filtered = datasetRuns;
    if (selectedProblem) filtered = filtered.filter((r) => r.corruption_type === selectedProblem);

    if (dimension === 'severity')
      return Array.from(new Set(filtered.map((r) => r.corruption_severity.toString()))).sort(
        (a, b) => parseFloat(a) - parseFloat(b)
      );
    if (dimension === 'remediation') return Array.from(new Set(filtered.map((r) => r.remediation_strategy)));
    if (dimension === 'model') return Array.from(new Set(filtered.map((r) => r.model_name)));
    return [];
  };

  const severities = getAvailableOptions('severity');
  const remediations = getAvailableOptions('remediation');
  const models = getAvailableOptions('model');

  useEffect(() => {
    if (severities.length > 0 && !severities.includes(selectedSeverity)) setSelectedSeverity(severities[0]);
  }, [severities, selectedSeverity]);

  useEffect(() => {
    if (remediations.length > 0 && !remediations.includes(selectedRemediation))
      setSelectedRemediation(remediations[0]);
  }, [remediations, selectedRemediation]);

  useEffect(() => {
    if (models.length > 0 && !models.includes(selectedModel)) setSelectedModel(models[0]);
  }, [models, selectedModel]);

  const matchedRuns = useMemo(() => {
    let filtered = datasetRuns.filter((r) => r.corruption_type === selectedProblem);

    if (compareMode === 'severity') {
      filtered = filtered.filter(
        (r) => r.remediation_strategy === selectedRemediation && r.model_name === selectedModel
      );
      filtered.sort((a, b) => a.corruption_severity - b.corruption_severity);
    } else if (compareMode === 'model') {
      filtered = filtered.filter(
        (r) => r.remediation_strategy === selectedRemediation && r.corruption_severity.toString() === selectedSeverity
      );
    } else if (compareMode === 'remediation') {
      filtered = filtered.filter(
        (r) => r.model_name === selectedModel && r.corruption_severity.toString() === selectedSeverity
      );
    }
    return filtered;
  }, [datasetRuns, compareMode, selectedProblem, selectedSeverity, selectedRemediation, selectedModel]);

  const uniqueMatchedRuns = useMemo(() => {
    const map = new Map<string, ResearchRunResult>();
    for (const r of matchedRuns) {
      let key = '';
      if (compareMode === 'severity') key = r.corruption_severity.toString();
      if (compareMode === 'model') key = r.model_name;
      if (compareMode === 'remediation') key = r.remediation_strategy;
      if (!map.has(key)) {
        map.set(key, r);
      }
    }
    return Array.from(map.values());
  }, [matchedRuns, compareMode]);

  const getSeverityTierLabel = (sev: number) => {
    if (sev <= 0.15) return 'Low';
    if (sev <= 0.35) return 'Medium';
    return 'High';
  };

  const chartData = useMemo(() => {
    return uniqueMatchedRuns.map((r) => {
      let name = '';
      if (compareMode === 'severity')
        name = `${(r.corruption_severity * 100).toFixed(0)}% (${getSeverityTierLabel(r.corruption_severity)})`;
      if (compareMode === 'model') name = r.model_name.replace('_', ' ').toUpperCase();
      if (compareMode === 'remediation') name = r.remediation_strategy;

      return {
        name,
        Baseline: (r.baseline?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Corrupted: (r.corrupted?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Remediated: (r.remediated?.ml_evaluation?.metrics as any)?.[metric] || 0,
      };
    });
  }, [uniqueMatchedRuns, compareMode, metric]);

  useEffect(() => {
    if (compareMode !== 'remediation' || uniqueMatchedRuns.length < 2) {
      setStrategyComparisons([]);
      return;
    }

    const fetchStrategyStats = async () => {
      setIsComparingStats(true);
      try {
        const pairs: Array<[ResearchRunResult, ResearchRunResult]> = [];
        for (let i = 0; i < uniqueMatchedRuns.length; i++) {
          for (let j = i + 1; j < uniqueMatchedRuns.length; j++) {
            pairs.push([uniqueMatchedRuns[i], uniqueMatchedRuns[j]]);
          }
        }

        const results = await Promise.all(
          pairs.slice(0, 6).map(async ([r1, r2]) => {
            const resp = await apiClient.post('/compare/strategies', {
              run_id_1: r1.research_run_id,
              run_id_2: r2.research_run_id,
            });
            return {
              pairLabel: `${r1.remediation_strategy} vs ${r2.remediation_strategy}`,
              strategy_1: r1.remediation_strategy,
              strategy_2: r2.remediation_strategy,
              ...resp.data,
            } as StrategyComparisonResult;
          })
        );
        setStrategyComparisons(results);
      } catch (err) {
        console.error('Failed to compute pairwise strategy comparisons:', err);
        setStrategyComparisons([]);
      } finally {
        setIsComparingStats(false);
      }
    };

    fetchStrategyStats();
  }, [compareMode, uniqueMatchedRuns]);

  const recoveryData = useMemo(() => {
    return uniqueMatchedRuns.map((r) => {
      const b = (r.baseline?.ml_evaluation?.metrics as any)?.[metric] || 0;
      const c = (r.corrupted?.ml_evaluation?.metrics as any)?.[metric] || 0;
      const rem = (r.remediated?.ml_evaluation?.metrics as any)?.[metric] || 0;

      const diffBase = b - c;
      const diffRem = rem - c;
      let recoveryScore = 'N/A';

      if (Math.abs(diffBase) > 0.0001) {
        const score = diffRem / diffBase;
        recoveryScore = `${(score * 100).toFixed(1)}%`;
      } else if (Math.abs(b - rem) < 0.0001) {
        recoveryScore = '100.0%';
      }

      let label = '';
      if (compareMode === 'severity')
        label = `${(r.corruption_severity * 100).toFixed(0)}% (${getSeverityTierLabel(r.corruption_severity)})`;
      if (compareMode === 'model') label = r.model_name.replace('_', ' ').toUpperCase();
      if (compareMode === 'remediation') label = r.remediation_strategy;

      return {
        id: r.research_run_id,
        label,
        b: b.toFixed(4),
        c: c.toFixed(4),
        rem: rem.toFixed(4),
        recoveryScore,
      };
    });
  }, [uniqueMatchedRuns, compareMode, metric]);

  const handleExportCsv = () => {
    if (recoveryData.length === 0) return;
    const headers = ['Condition', 'Metric', 'Baseline', 'Corrupted', 'Remediated', 'Recovery_Score'];
    const rows = recoveryData.map((row) => [row.label, metric, row.b, row.c, row.rem, row.recoveryScore].join(','));
    const csv = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `dq_comparison_${compareMode}_${metric}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-slate-200 shadow-xs">
        <Loader2 size={32} className="text-blue-600 animate-spin mb-4" />
        <p className="text-sm text-slate-500">Loading saved research runs for cross-experiment comparison...</p>
      </div>
    );
  }

  if (error || runs.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-slate-300 shadow-xs p-6 text-center">
        <div className="w-12 h-12 bg-blue-50 rounded-full flex items-center justify-center mb-4 border border-blue-100">
          <HelpCircle className="text-blue-600" size={24} />
        </div>
        <h3 className="text-lg font-bold text-slate-900 mb-2">How Research Comparisons Work</h3>
        <p className="text-sm text-slate-600 mb-6 max-w-md leading-relaxed">
          {error ||
            'This page compares multiple completed Controlled Experiments side-by-side to answer: (1) How severity affects accuracy, (2) Which ML model is most resilient, and (3) Which remediation strategy recovers best.'}
        </p>
        <Link
          to="/experiment"
          className="inline-flex items-center gap-2 bg-blue-600 text-white px-5 py-2.5 rounded-lg text-sm font-semibold hover:bg-blue-700 transition-colors shadow-xs"
        >
          Run a Benchmark Sweep <ArrowRight size={16} />
        </Link>
      </div>
    );
  }

  const activeModeCard = MODE_CARDS.find((m) => m.id === compareMode)!;

  return (
    <div className="space-y-6 animate-in fade-in duration-500 pb-12">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Cross-Experiment Comparisons</h2>
          <p className="text-sm text-slate-500 mt-1">
            Compare multiple completed runs side-by-side to generate the benchmark charts from your research study
          </p>
        </div>
        {recoveryData.length > 0 && (
          <button
            onClick={handleExportCsv}
            className="inline-flex items-center gap-2 bg-white border border-slate-300 text-slate-700 px-4 py-2 rounded-lg text-sm font-semibold hover:bg-slate-50 transition-colors shadow-xs"
          >
            <Download size={16} /> Export Table CSV
          </button>
        )}
      </div>

      {/* Step 1: Choose Research Question (3 Intuitive Mode Cards) */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {MODE_CARDS.map((card) => {
          const Icon = card.icon;
          const active = compareMode === card.id;
          return (
            <button
              key={card.id}
              type="button"
              onClick={() => setCompareMode(card.id)}
              className={`p-4 rounded-xl border text-left transition-all flex flex-col justify-between ${
                active
                  ? 'bg-blue-50/70 border-blue-500 ring-1 ring-blue-500 shadow-xs'
                  : 'bg-white border-slate-200 hover:border-slate-300'
              }`}
            >
              <div>
                <div className="flex items-center gap-2 mb-2">
                  <div
                    className={`p-1.5 rounded-lg ${
                      active ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-600'
                    }`}
                  >
                    <Icon size={16} />
                  </div>
                  <span className="font-bold text-sm text-slate-900">{card.title}</span>
                </div>
                <p className="text-xs text-slate-600 leading-relaxed">{card.question}</p>
              </div>
              <div className="mt-3 pt-2 border-t border-slate-200/70 text-[11px] text-slate-500">
                Requires: {card.requires}
              </div>
            </button>
          );
        })}
      </div>

      {/* Step 2: Held-Constant Filters */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Filter Conditions to Compare</h3>
            <p className="text-xs text-slate-500">
              Select the fixed Dataset, DQ Problem, and Metric—everything else is plotted across the X-axis.
            </p>
          </div>
          <span className="text-xs font-medium bg-slate-100 text-slate-600 px-2.5 py-1 rounded-md">
            {uniqueMatchedRuns.length} matching run{uniqueMatchedRuns.length === 1 ? '' : 's'}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">Dataset</label>
            <select
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {datasets.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">
              DQ Problem
            </label>
            <select
              value={selectedProblem}
              onChange={(e) => setSelectedProblem(e.target.value)}
              className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {problems.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">Metric</label>
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value)}
              className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-slate-50 font-medium focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="accuracy">Accuracy</option>
              <option value="f1_score">F1 Score</option>
              <option value="precision">Precision</option>
              <option value="recall">Recall</option>
              <option value="roc_auc">ROC AUC</option>
            </select>
          </div>

          {compareMode !== 'severity' && (
            <div>
              <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">
                Fixed Severity
              </label>
              <select
                value={selectedSeverity}
                onChange={(e) => setSelectedSeverity(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {severities.map((d) => (
                  <option key={d} value={d}>
                    {(parseFloat(d) * 100).toFixed(0)}% ({getSeverityTierLabel(parseFloat(d))})
                  </option>
                ))}
              </select>
            </div>
          )}

          {compareMode !== 'remediation' && (
            <div>
              <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">
                Fixed Remediation
              </label>
              <select
                value={selectedRemediation}
                onChange={(e) => setSelectedRemediation(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {remediations.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>
          )}

          {compareMode !== 'model' && (
            <div>
              <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">
                Fixed Model
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {models.map((d) => (
                  <option key={d} value={d}>
                    {d.replace('_', ' ').toUpperCase()}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </div>

      {/* Helpful banner if only 1 data point is currently available */}
      {uniqueMatchedRuns.length === 1 && (
        <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <AlertCircle className="text-amber-600 mt-0.5 shrink-0" size={18} />
            <div className="text-xs sm:text-sm text-amber-900">
              <span className="font-bold">Only 1 experiment run matches this filter so far.</span>{' '}
              To see a real multi-point comparison curve or bar chart here, go to{' '}
              <span className="font-semibold">Experiment Configuration</span> and choose one of the{' '}
              <span className="font-semibold">Benchmark Sweeps</span> (Severity Sweep, All 5 Models, or Compare All Strategies).
            </div>
          </div>
          <Link
            to="/experiment"
            className="shrink-0 bg-amber-600 text-white px-3.5 py-2 rounded-lg text-xs font-semibold hover:bg-amber-700 transition-colors"
          >
            Run Benchmark Sweep →
          </Link>
        </div>
      )}

      {chartData.length === 0 ? (
        <div className="bg-white p-12 rounded-xl border border-dashed border-slate-300 flex items-center justify-center text-center">
          <div>
            <AlertCircle size={24} className="text-slate-400 mx-auto mb-2" />
            <p className="text-sm text-slate-600 font-medium">No matching experiments found for this combination.</p>
            <p className="text-xs text-slate-400 mt-1">
              Try changing the filters above or run a Benchmark Sweep in Experiment Configuration.
            </p>
          </div>
        </div>
      ) : (
        <>
          {/* Plain-English Chart Summary + Visualization */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs flex flex-col">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
              <div className="flex items-center gap-2">
                <LineChartIcon className="text-blue-600" size={20} />
                <h3 className="font-bold text-slate-900 text-base sm:text-lg">{activeModeCard.title}</h3>
              </div>
              <div className="flex items-center gap-3 text-xs text-slate-500">
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded-full bg-blue-500" /> Baseline (Clean)
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded-full bg-red-500" /> Corrupted (Broken)
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" /> Remediated (Fixed)
                </span>
              </div>
            </div>

            <div className="mb-5 bg-slate-50 border border-slate-200/80 rounded-lg px-4 py-2.5 text-xs text-slate-700">
              <strong>Reading this chart:</strong> Comparing <strong>{METRIC_LABELS[metric] || metric}</strong> on{' '}
              <span className="font-mono">{selectedDataset}</span> under <strong>{selectedProblem}</strong>
              {compareMode === 'severity' && ` (Remediation: ${selectedRemediation}, Model: ${selectedModel.replace('_', ' ')})`}
              {compareMode === 'model' &&
                ` (Severity: ${(parseFloat(selectedSeverity || '0') * 100).toFixed(0)}%, Remediation: ${selectedRemediation})`}
              {compareMode === 'remediation' &&
                ` (Severity: ${(parseFloat(selectedSeverity || '0') * 100).toFixed(0)}%, Model: ${selectedModel.replace('_', ' ')})`}
              . The closer the <span className="text-emerald-700 font-semibold">green Remediated</span> line/bar gets to{' '}
              <span className="text-blue-700 font-semibold">blue Baseline</span>, the better the fix recovered lost performance.
            </div>

            <div className="w-full h-80 min-h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                {compareMode === 'severity' ? (
                  <LineChart data={chartData} margin={{ top: 5, right: 15, left: -15, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                    <Tooltip cursor={{ fill: '#F8FAFC' }} contentStyle={{ borderRadius: '8px', border: '1px solid #E2E8F0' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                    <Line type="monotone" dataKey="Baseline" stroke="#3B82F6" strokeWidth={2} strokeDasharray="5 5" isAnimationActive={false} />
                    <Line type="monotone" dataKey="Corrupted" stroke="#EF4444" strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="Remediated" stroke="#10B981" strokeWidth={2.5} isAnimationActive={false} />
                  </LineChart>
                ) : (
                  <BarChart data={chartData} margin={{ top: 5, right: 15, left: -15, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                    <Tooltip cursor={{ fill: '#F8FAFC' }} contentStyle={{ borderRadius: '8px', border: '1px solid #E2E8F0' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                    <Bar dataKey="Baseline" fill="#3B82F6" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="Corrupted" fill="#EF4444" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="Remediated" fill="#10B981" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                )}
              </ResponsiveContainer>
            </div>

            <div className="mt-4 bg-blue-50/50 p-3 rounded-lg border border-blue-100 flex gap-3 text-xs text-slate-600">
              <Info className="text-blue-500 shrink-0 mt-0.5" size={16} />
              <p>
                These visualizations summarize measured model performance across controlled experimental conditions using fixed random seeds and an 80:20 stratified split.
              </p>
            </div>
          </div>

          {/* Remediation Effectiveness / Recovery Measurement */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-xs overflow-hidden flex flex-col">
            <div className="px-6 py-4 border-b border-slate-100 bg-slate-50/70">
              <h3 className="font-bold text-slate-800 text-sm">Recovery Score Breakdown</h3>
              <p className="text-xs text-slate-500 mt-1">
                Formula: <code>(Remediated - Corrupted) / (Baseline - Corrupted)</code> ·{' '}
                <strong>100%</strong> = completely restored back to clean Baseline; <strong>0%</strong> = no improvement.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left whitespace-nowrap">
                <thead className="text-xs text-slate-500 bg-white uppercase border-b border-slate-100">
                  <tr>
                    <th className="px-6 py-3 font-semibold">
                      {compareMode === 'severity' && 'Severity Level'}
                      {compareMode === 'model' && 'Model Architecture'}
                      {compareMode === 'remediation' && 'Remediation Strategy'}
                    </th>
                    <th className="px-6 py-3 font-semibold text-blue-700">Baseline</th>
                    <th className="px-6 py-3 font-semibold text-red-700">Corrupted</th>
                    <th className="px-6 py-3 font-semibold text-emerald-700">Remediated</th>
                    <th className="px-6 py-3 font-semibold text-slate-900">Recovery Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {recoveryData.map((row) => (
                    <tr key={row.id} className="hover:bg-slate-50">
                      <td className="px-6 py-3 font-medium text-slate-900">{row.label}</td>
                      <td className="px-6 py-3 text-slate-700 font-mono">{row.b}</td>
                      <td className="px-6 py-3 text-slate-700 font-mono">{row.c}</td>
                      <td className="px-6 py-3 text-slate-700 font-mono">{row.rem}</td>
                      <td className="px-6 py-3">
                        <span
                          className={`font-mono font-semibold px-2.5 py-0.5 rounded-md text-xs ${
                            row.recoveryScore === 'N/A'
                              ? 'bg-slate-100 text-slate-600'
                              : row.recoveryScore.startsWith('-')
                              ? 'bg-red-100 text-red-700'
                              : 'bg-emerald-100 text-emerald-700'
                          }`}
                        >
                          {row.recoveryScore}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Strategy 1 vs Strategy 2 Paired Statistical Comparison (Table 7.8) */}
          {compareMode === 'remediation' && (
            <div className="bg-white rounded-xl border border-slate-200 shadow-xs overflow-hidden flex flex-col">
              <div className="px-6 py-4 border-b border-slate-100 bg-slate-50/70 flex items-center gap-2">
                <Activity className="text-blue-600" size={16} />
                <div>
                  <h3 className="font-bold text-slate-800 text-sm">
                    Pairwise Strategy Statistical Significance (McNemar&apos;s Test, α = 0.05)
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Tests whether one remediation strategy&apos;s improvement over another is statistically genuine (p &lt; 0.05) rather than random chance.
                  </p>
                </div>
              </div>
              {isComparingStats ? (
                <div className="p-8 flex items-center justify-center gap-2 text-sm text-slate-500">
                  <Loader2 size={18} className="animate-spin text-blue-600" /> Computing paired McNemar significance tests...
                </div>
              ) : strategyComparisons.length === 0 ? (
                <div className="p-6 text-sm text-slate-500">
                  Run at least two remediation strategies under the same dataset, problem, severity, and model to view pairwise significance tests.
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left whitespace-nowrap">
                    <thead className="text-xs text-slate-500 bg-white uppercase border-b border-slate-100">
                      <tr>
                        <th className="px-6 py-3 font-semibold">Comparison</th>
                        <th className="px-6 py-3 font-semibold">Chi² Statistic</th>
                        <th className="px-6 py-3 font-semibold">p-value</th>
                        <th className="px-6 py-3 font-semibold">Discrepancy</th>
                        <th className="px-6 py-3 font-semibold">Significance (α = 0.05)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {strategyComparisons.map((cmp) => (
                        <tr key={cmp.pairLabel} className="hover:bg-slate-50">
                          <td className="px-6 py-3 font-medium text-slate-900">{cmp.pairLabel}</td>
                          {cmp.status === 'SUCCESS' ? (
                            <>
                              <td className="px-6 py-3 text-slate-700 font-mono">{cmp.test_statistic?.toFixed(4)}</td>
                              <td className="px-6 py-3 text-slate-700 font-mono">
                                {cmp.p_value !== undefined
                                  ? cmp.p_value < 0.001
                                    ? '< 0.001'
                                    : cmp.p_value.toFixed(4)
                                  : 'N/A'}
                              </td>
                              <td className="px-6 py-3 text-slate-600 font-mono">{cmp.effect_size || 'N/A'}</td>
                              <td className="px-6 py-3">
                                <span
                                  className={`text-xs font-semibold px-2 py-0.5 rounded-md ${
                                    cmp.significant ? 'bg-blue-100 text-blue-800' : 'bg-slate-100 text-slate-700'
                                  }`}
                                >
                                  {cmp.significant ? 'Statistically Significant' : 'Not Significant'}
                                </span>
                              </td>
                            </>
                          ) : (
                            <td colSpan={4} className="px-6 py-3 text-xs text-slate-500">
                              {cmp.error_message || 'Paired comparison unavailable.'}
                            </td>
                          )}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
