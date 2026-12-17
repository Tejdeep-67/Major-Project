import { useState, useEffect, useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';
import { LineChart as LineChartIcon, AlertCircle, Loader2, Info, Download, Activity } from 'lucide-react';
import { apiClient } from '../api/client';
import type { ResearchRunResult, ExperimentResult } from '../types';
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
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

  // Compare mode: 'severity' | 'model' | 'remediation'
  const [compareMode, setCompareMode] = useState<'severity' | 'model' | 'remediation'>(validInitialMode);

  // Selected metric
  const [metric, setMetric] = useState<string>('f1_score');

  // Filters
  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [selectedProblem, setSelectedProblem] = useState<string>('');
  const [selectedSeverity, setSelectedSeverity] = useState<string>('');
  const [selectedRemediation, setSelectedRemediation] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>('');

  // Strategy statistical comparisons (Table 7.8)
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

        // Controlled runs provide Baseline -> Corrupted -> Remediated benchmark parity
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

  // Keep dependent filters valid when dataset or problem changes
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

  // Deduplicate runs per x-axis key (taking the most recent run if duplicates exist)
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

  // Chart Data Generation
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

  // Fetch pairwise Strategy 1 vs Strategy 2 McNemar comparisons in Remediation mode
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

  // Effectiveness / Recovery Table Calculation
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
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-gray-200 shadow-sm">
        <Loader2 size={32} className="text-blue-600 animate-spin mb-4" />
        <p className="text-sm text-gray-500">Loading comprehensive experiment data...</p>
      </div>
    );
  }

  if (error || runs.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-gray-300 shadow-sm">
        <div className="w-12 h-12 bg-gray-50 rounded-full flex items-center justify-center mb-4 border border-gray-100">
          <AlertCircle className="text-gray-400" size={24} />
        </div>
        <h3 className="text-lg font-medium text-gray-900 mb-2">Insufficient Data for Comparison</h3>
        <p className="text-sm text-gray-500 mb-6 text-center max-w-sm">
          {error || 'Run controlled benchmark experiments (or a Benchmark Sweep) to unlock cross-experiment comparisons.'}
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-in fade-in duration-500 pb-12">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Research Comparisons</h2>
          <p className="text-sm text-gray-500 mt-1">
            Cross-experiment analysis across severity tiers, ML models, and competing remediation strategies
          </p>
        </div>
        {recoveryData.length > 0 && (
          <button
            onClick={handleExportCsv}
            className="inline-flex items-center gap-2 bg-white border border-gray-300 text-gray-700 px-4 py-2 rounded-lg text-sm font-medium hover:bg-gray-50 transition-colors"
          >
            <Download size={16} /> Export Table CSV
          </button>
        )}
      </div>

      {/* Configuration */}
      <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm space-y-4">
        <div className="flex flex-wrap gap-4 items-end">
          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Analysis Mode</label>
            <select
              value={compareMode}
              onChange={(e) => setCompareMode(e.target.value as any)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-blue-50/30 font-medium focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="severity">Severity Analysis (Low / Med / High)</option>
              <option value="model">Model Comparison (5 Classifiers)</option>
              <option value="remediation">Remediation Strategy Comparison</option>
            </select>
          </div>

          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Metric</label>
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-gray-50 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="accuracy">Accuracy</option>
              <option value="f1_score">F1 Score</option>
              <option value="precision">Precision</option>
              <option value="recall">Recall</option>
              <option value="roc_auc">ROC AUC</option>
            </select>
          </div>

          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Dataset</label>
            <select
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {datasets.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">DQ Problem</label>
            <select
              value={selectedProblem}
              onChange={(e) => setSelectedProblem(e.target.value)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {problems.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap gap-4 items-end pt-2 border-t border-gray-100">
          {compareMode !== 'severity' && (
            <div className="flex-1 min-w-[150px]">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Severity Filter</label>
              <select
                value={selectedSeverity}
                onChange={(e) => setSelectedSeverity(e.target.value)}
                className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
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
            <div className="flex-1 min-w-[150px]">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Remediation Filter</label>
              <select
                value={selectedRemediation}
                onChange={(e) => setSelectedRemediation(e.target.value)}
                className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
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
            <div className="flex-1 min-w-[150px]">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Model Filter</label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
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

      {chartData.length === 0 ? (
        <div className="bg-white p-12 rounded-xl border border-dashed border-gray-300 flex items-center justify-center text-center">
          <div>
            <AlertCircle size={24} className="text-gray-400 mx-auto mb-2" />
            <p className="text-sm text-gray-500">No matching experiments found for this configuration.</p>
          </div>
        </div>
      ) : (
        <>
          {/* Chart */}
          <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm flex flex-col">
            <div className="flex items-center gap-2 mb-6">
              <LineChartIcon className="text-blue-600" size={20} />
              <h3 className="font-semibold text-gray-800 text-lg">
                {compareMode === 'severity' && 'Performance Across Severity Tiers'}
                {compareMode === 'model' && 'Performance Across Machine Learning Models'}
                {compareMode === 'remediation' && 'Performance Across Remediation Strategies'}
              </h3>
            </div>

            <div className="w-full h-80 min-h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                {compareMode === 'severity' ? (
                  <LineChart data={chartData} margin={{ top: 5, right: 10, left: -20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                    <Tooltip cursor={{ fill: '#F3F4F6' }} contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                    <Line type="monotone" dataKey="Baseline" stroke="#3B82F6" strokeWidth={2} strokeDasharray="5 5" />
                    <Line type="monotone" dataKey="Corrupted" stroke="#EF4444" strokeWidth={2} />
                    <Line type="monotone" dataKey="Remediated" stroke="#10B981" strokeWidth={2} />
                  </LineChart>
                ) : (
                  <BarChart data={chartData} margin={{ top: 5, right: 10, left: -20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                    <Tooltip cursor={{ fill: '#F3F4F6' }} contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                    <Bar dataKey="Baseline" fill="#3B82F6" radius={[2, 2, 0, 0]} />
                    <Bar dataKey="Corrupted" fill="#EF4444" radius={[2, 2, 0, 0]} />
                    <Bar dataKey="Remediated" fill="#10B981" radius={[2, 2, 0, 0]} />
                  </BarChart>
                )}
              </ResponsiveContainer>
            </div>

            <div className="mt-4 bg-blue-50/50 p-3 rounded-lg border border-blue-100 flex gap-3 text-sm text-gray-600">
              <Info className="text-blue-500 shrink-0 mt-0.5" size={16} />
              <p>
                These visualizations summarize measured model performance across experimental conditions. They do not establish causality beyond the experimental design.
              </p>
            </div>
          </div>

          {/* Remediation Effectiveness / Recovery Measurement */}
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden flex flex-col">
            <div className="px-6 py-4 border-b border-gray-100 bg-gray-50/50">
              <h3 className="font-semibold text-gray-800 text-sm">Remediation Effectiveness / Recovery Measurement</h3>
              <p className="text-xs text-gray-500 mt-1">
                Derived display calculation: <code>(Remediated - Corrupted) / (Baseline - Corrupted)</code>
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left whitespace-nowrap">
                <thead className="text-xs text-gray-500 bg-white uppercase border-b border-gray-100">
                  <tr>
                    <th className="px-6 py-3 font-medium">
                      {compareMode === 'severity' && 'Severity Level'}
                      {compareMode === 'model' && 'Model Architecture'}
                      {compareMode === 'remediation' && 'Remediation Strategy'}
                    </th>
                    <th className="px-6 py-3 font-medium text-blue-700">Baseline</th>
                    <th className="px-6 py-3 font-medium text-red-700">Corrupted</th>
                    <th className="px-6 py-3 font-medium text-green-700">Remediated</th>
                    <th className="px-6 py-3 font-medium text-gray-900">Recovery Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                  {recoveryData.map((row) => (
                    <tr key={row.id} className="hover:bg-gray-50">
                      <td className="px-6 py-3 font-medium text-gray-900">{row.label}</td>
                      <td className="px-6 py-3 text-gray-700 font-mono">{row.b}</td>
                      <td className="px-6 py-3 text-gray-700 font-mono">{row.c}</td>
                      <td className="px-6 py-3 text-gray-700 font-mono">{row.rem}</td>
                      <td className="px-6 py-3">
                        <span
                          className={`font-mono font-medium px-2 py-0.5 rounded ${
                            row.recoveryScore === 'N/A'
                              ? 'bg-gray-100 text-gray-600'
                              : row.recoveryScore.startsWith('-')
                              ? 'bg-red-100 text-red-700'
                              : 'bg-green-100 text-green-700'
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
            <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden flex flex-col">
              <div className="px-6 py-4 border-b border-gray-100 bg-gray-50/50 flex items-center gap-2">
                <Activity className="text-blue-600" size={16} />
                <div>
                  <h3 className="font-semibold text-gray-800 text-sm">
                    Pairwise Strategy Statistical Significance (McNemar&apos;s Test, α = 0.05)
                  </h3>
                  <p className="text-xs text-gray-500 mt-0.5">
                    Compares paired test-set predictions between remediation strategies under identical dataset, target, and random seed.
                  </p>
                </div>
              </div>
              {isComparingStats ? (
                <div className="p-8 flex items-center justify-center gap-2 text-sm text-gray-500">
                  <Loader2 size={18} className="animate-spin text-blue-600" /> Computing paired McNemar significance tests...
                </div>
              ) : strategyComparisons.length === 0 ? (
                <div className="p-6 text-sm text-gray-500">
                  Run at least two remediation strategies under the same dataset, problem, severity, and model to view pairwise significance tests.
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left whitespace-nowrap">
                    <thead className="text-xs text-gray-500 bg-white uppercase border-b border-gray-100">
                      <tr>
                        <th className="px-6 py-3 font-medium">Comparison</th>
                        <th className="px-6 py-3 font-medium">Chi² Statistic</th>
                        <th className="px-6 py-3 font-medium">p-value</th>
                        <th className="px-6 py-3 font-medium">Discrepancy</th>
                        <th className="px-6 py-3 font-medium">Significance (α = 0.05)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-100">
                      {strategyComparisons.map((cmp) => (
                        <tr key={cmp.pairLabel} className="hover:bg-gray-50">
                          <td className="px-6 py-3 font-medium text-gray-900">{cmp.pairLabel}</td>
                          {cmp.status === 'SUCCESS' ? (
                            <>
                              <td className="px-6 py-3 text-gray-700 font-mono">{cmp.test_statistic?.toFixed(4)}</td>
                              <td className="px-6 py-3 text-gray-700 font-mono">
                                {cmp.p_value !== undefined
                                  ? cmp.p_value < 0.001
                                    ? '< 0.001'
                                    : cmp.p_value.toFixed(4)
                                  : 'N/A'}
                              </td>
                              <td className="px-6 py-3 text-gray-600 font-mono">{cmp.effect_size || 'N/A'}</td>
                              <td className="px-6 py-3">
                                <span
                                  className={`text-xs font-semibold px-2 py-0.5 rounded ${
                                    cmp.significant ? 'bg-blue-100 text-blue-800' : 'bg-gray-100 text-gray-700'
                                  }`}
                                >
                                  {cmp.significant ? 'Statistically Significant' : 'Not Significant'}
                                </span>
                              </td>
                            </>
                          ) : (
                            <td colSpan={4} className="px-6 py-3 text-xs text-gray-500">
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
