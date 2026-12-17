import { useState, useEffect } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { AlertCircle, Lock, Loader2, Play, Settings2, FlaskConical, Sparkles } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { apiClient } from '../api/client';

const MODEL_LABELS: Record<string, string> = {
  logistic_regression: 'Logistic Regression',
  decision_tree: 'Decision Tree',
  random_forest: 'Random Forest',
  svm: 'Support Vector Machine (SVM)',
  xgboost: 'XGBoost',
};

const CORRUPTION_LABELS: Record<string, string> = {
  None: 'None (Baseline only)',
  MissingValues: 'Missing Values',
  Outliers: 'Numerical Outliers',
  DuplicateRecords: 'Duplicate Records',
  MislabeledData: 'Mislabeled Data (Label Noise)',
  ClassImbalance: 'Class Imbalance',
};

const REMEDIATION_LABELS: Record<string, string> = {
  None: 'None (No Remediation)',
  auto_remediate: 'Auto-Remediate All Detected Issues',
  mean: 'Mean Imputation',
  median: 'Median Imputation',
  knn: 'KNN Imputation (n=5)',
  iqr: 'IQR Clipping (1.5×IQR)',
  'z-score': 'Z-Score Capping',
  isolation_forest: 'Isolation Forest Filtering',
  exact_deduplication: 'Strategy 1: Exact Deduplication',
  feature_deduplication: 'Strategy 2: Feature Consensus Deduplication',
  noise_filtering: 'Strategy 1: Confident Noise Filtering',
  knn_relabeling: 'Strategy 2: KNN Consensus Relabeling',
  random_oversampling: 'Random Oversampling',
  random_undersampling: 'Random Undersampling',
  smote: 'SMOTE Synthetic Oversampling',
};

const SEVERITY_TIERS = [
  { label: 'Low (10%)', value: 0.1 },
  { label: 'Medium (30%)', value: 0.3 },
  { label: 'High (50%)', value: 0.5 },
];

type ExecutionScope = 'single' | 'severity_sweep' | 'model_sweep' | 'strategy_sweep';

export default function ExperimentPage() {
  const { fileId, fileName, profile } = useAppContext();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();

  const initialMode = searchParams.get('mode') === 'direct' ? 'direct' : 'controlled';
  const [runMode, setRunMode] = useState<'controlled' | 'direct'>(initialMode);
  const [executionScope, setExecutionScope] = useState<ExecutionScope>('single');

  const [options, setOptions] = useState({
    corruptions: [] as string[],
    remediations: [] as string[],
    models: [] as string[],
  });
  const [isLoadingOptions, setIsLoadingOptions] = useState(true);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [progressText, setProgressText] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  // Form State
  const [targetColumn, setTargetColumn] = useState('');
  const [corruptionType, setCorruptionType] = useState('MissingValues');
  const [corruptionSeverity, setCorruptionSeverity] = useState(0.1);
  const [remediationStrategy, setRemediationStrategy] = useState('knn');
  const [modelName, setModelName] = useState('random_forest');
  const [randomSeed, setRandomSeed] = useState(42);

  useEffect(() => {
    const modeParam = searchParams.get('mode');
    if (modeParam === 'direct' || modeParam === 'controlled') {
      setRunMode(modeParam);
    }
  }, [searchParams]);

  // Fetch options on mount
  useEffect(() => {
    if (!profile) return;

    const allCols = [...(profile.columns.numerical || []), ...(profile.columns.categorical || [])];
    if (allCols.length > 0 && !targetColumn) {
      setTargetColumn(allCols[allCols.length - 1]);
    }

    const fetchOptions = async () => {
      try {
        const [corrRes, remRes, modRes] = await Promise.all([
          apiClient.get('/corruptions'),
          apiClient.get('/remediations'),
          apiClient.get('/models'),
        ]);

        setOptions({
          corruptions: corrRes.data.options,
          remediations: remRes.data.options,
          models: modRes.data.options,
        });

        if (modRes.data.options.length > 0 && !modRes.data.options.includes(modelName)) {
          setModelName(modRes.data.options[0]);
        }
      } catch (err) {
        console.error(err);
        setError('Failed to load experiment options from the server.');
      } finally {
        setIsLoadingOptions(false);
      }
    };

    fetchOptions();
  }, [profile]);

  const getValidRemediations = () => {
    if (runMode === 'direct') {
      const directList = options.remediations.filter((r) => r !== 'None');
      return directList.length > 0 ? directList : ['auto_remediate'];
    }
    if (corruptionType === 'MissingValues') {
      return options.remediations.filter((r) => ['None', 'mean', 'median', 'knn'].includes(r));
    }
    if (corruptionType === 'Outliers') {
      return options.remediations.filter((r) => ['None', 'iqr', 'z-score', 'isolation_forest'].includes(r));
    }
    if (corruptionType === 'DuplicateRecords') {
      return options.remediations.filter((r) => ['None', 'exact_deduplication', 'feature_deduplication'].includes(r));
    }
    if (corruptionType === 'MislabeledData') {
      return options.remediations.filter((r) => ['None', 'noise_filtering', 'knn_relabeling'].includes(r));
    }
    if (corruptionType === 'ClassImbalance') {
      return options.remediations.filter((r) =>
        ['None', 'random_oversampling', 'random_undersampling', 'smote'].includes(r)
      );
    }
    return ['None'];
  };

  useEffect(() => {
    if (runMode === 'direct') {
      if (options.remediations.includes('auto_remediate') && remediationStrategy === 'None') {
        setRemediationStrategy('auto_remediate');
      } else if (!getValidRemediations().includes(remediationStrategy)) {
        setRemediationStrategy(getValidRemediations()[0] || 'auto_remediate');
      }
      setExecutionScope('single');
    } else {
      const valid = getValidRemediations();
      if (!valid.includes(remediationStrategy)) {
        setRemediationStrategy(valid.find((v) => v !== 'None') || 'None');
      }
    }
  }, [runMode, corruptionType, options.remediations]);

  const handleSubmit = async () => {
    if (!fileId || !fileName) return;

    setIsSubmitting(true);
    setError(null);
    setProgressText('');

    try {
      if (runMode === 'direct' || executionScope === 'single') {
        setProgressText(
          runMode === 'direct'
            ? 'Evaluating Raw vs. Remediated dataset...'
            : 'Executing Baseline → Corrupted → Remediated...'
        );
        const payload = {
          file_id: fileId,
          dataset_name: fileName,
          target_column: targetColumn,
          corruption_type: runMode === 'direct' ? 'Existing' : corruptionType,
          corruption_severity: runMode === 'direct' ? 0.0 : corruptionSeverity,
          remediation_strategy: remediationStrategy,
          model_name: modelName,
          random_seed: randomSeed,
          run_mode: runMode,
        };

        const response = await apiClient.post('/experiment', payload);
        const result = response.data;

        if (result.experiment_status === 'FAILED') {
          throw new Error(result.error_message || 'Experiment execution failed.');
        }

        navigate(`/results?run_id=${result.research_run_id}`, { state: { result } });
        return;
      }

      // Batch Benchmark Sweeps (Controlled Mode)
      let runsToExecute: Array<{ severity: number; remediation: string; model: string; label: string }> = [];
      let compareTarget = 'severity';

      if (executionScope === 'severity_sweep') {
        compareTarget = 'severity';
        runsToExecute = SEVERITY_TIERS.map((tier) => ({
          severity: tier.value,
          remediation: remediationStrategy,
          model: modelName,
          label: tier.label,
        }));
      } else if (executionScope === 'model_sweep') {
        compareTarget = 'model';
        runsToExecute = options.models.map((m) => ({
          severity: corruptionSeverity,
          remediation: remediationStrategy,
          model: m,
          label: MODEL_LABELS[m] || m,
        }));
      } else if (executionScope === 'strategy_sweep') {
        compareTarget = 'remediation';
        const strategies = getValidRemediations().filter((s) => s !== 'None');
        runsToExecute = strategies.map((s) => ({
          severity: corruptionSeverity,
          remediation: s,
          model: modelName,
          label: REMEDIATION_LABELS[s] || s,
        }));
      }

      for (let i = 0; i < runsToExecute.length; i++) {
        const cfg = runsToExecute[i];
        setProgressText(`Running ${i + 1} of ${runsToExecute.length}: ${cfg.label}...`);
        const res = await apiClient.post('/experiment', {
          file_id: fileId,
          dataset_name: fileName,
          target_column: targetColumn,
          corruption_type: corruptionType,
          corruption_severity: cfg.severity,
          remediation_strategy: cfg.remediation,
          model_name: cfg.model,
          random_seed: randomSeed,
          run_mode: 'controlled',
        });
        if (res.data.experiment_status === 'FAILED') {
          throw new Error(`Batch run (${cfg.label}) failed: ${res.data.error_message || 'Unknown error'}`);
        }
      }

      navigate(`/compare?mode=${compareTarget}`);
    } catch (err: any) {
      console.error(err);
      setError(err.response?.data?.detail || err.message || 'An unexpected error occurred during execution.');
    } finally {
      setIsSubmitting(false);
      setProgressText('');
    }
  };

  if (!profile || !fileId || !fileName) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-gray-300 shadow-sm">
        <div className="w-12 h-12 bg-gray-50 rounded-full flex items-center justify-center mb-4 border border-gray-100">
          <Lock className="text-gray-400" size={24} />
        </div>
        <h3 className="text-lg font-medium text-gray-900 mb-2">No Dataset Selected</h3>
        <p className="text-sm text-gray-500 mb-6 text-center max-w-sm leading-relaxed">
          You must upload and profile a dataset before configuring a research experiment.
        </p>
        <button
          onClick={() => navigate('/dataset')}
          className="bg-blue-600 text-white px-5 py-2.5 rounded-lg font-medium text-sm hover:bg-blue-700 transition-colors shadow-sm"
        >
          Go to Dataset
        </button>
      </div>
    );
  }

  const allColumns = [...(profile.columns.numerical || []), ...(profile.columns.categorical || [])];
  const validRemediations = getValidRemediations();
  const outlierCount = Object.values(profile.outliers_iqr || {}).reduce((acc, o) => acc + (o.outliers_count || 0), 0);

  const isFormValid =
    Boolean(targetColumn) &&
    Boolean(modelName) &&
    Boolean(remediationStrategy) &&
    (runMode === 'direct' || Boolean(corruptionType));

  return (
    <div className="space-y-6 animate-in fade-in duration-500 pb-12">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Experiment Configuration</h2>
          <p className="text-sm text-gray-500 mt-1">
            Configure a controlled scientific study or directly remediate an already-corrupted dataset
          </p>
        </div>
      </div>

      {/* Mode Switcher */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <button
          type="button"
          disabled={isSubmitting}
          onClick={() => setRunMode('controlled')}
          className={`p-4 rounded-xl border text-left transition-all flex items-start gap-3 ${
            runMode === 'controlled'
              ? 'bg-blue-50/60 border-blue-500 ring-1 ring-blue-500 shadow-sm'
              : 'bg-white border-gray-200 hover:border-gray-300'
          }`}
        >
          <div className={`p-2 rounded-lg shrink-0 ${runMode === 'controlled' ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-500'}`}>
            <FlaskConical size={20} />
          </div>
          <div>
            <div className="font-semibold text-sm text-gray-900">Controlled Benchmark Mode (Paper Methodology)</div>
            <p className="text-xs text-gray-500 mt-1 leading-relaxed">
              Starts from a clean dataset, injects controlled degradation at Low/Medium/High severity, and compares Baseline → Corrupted → Remediated.
            </p>
          </div>
        </button>

        <button
          type="button"
          disabled={isSubmitting}
          onClick={() => setRunMode('direct')}
          className={`p-4 rounded-xl border text-left transition-all flex items-start gap-3 ${
            runMode === 'direct'
              ? 'bg-emerald-50/60 border-emerald-500 ring-1 ring-emerald-500 shadow-sm'
              : 'bg-white border-gray-200 hover:border-gray-300'
          }`}
        >
          <div className={`p-2 rounded-lg shrink-0 ${runMode === 'direct' ? 'bg-emerald-600 text-white' : 'bg-gray-100 text-gray-500'}`}>
            <Sparkles size={20} />
          </div>
          <div>
            <div className="font-semibold text-sm text-gray-900">Direct Remediation Mode (Already-Corrupted Dataset)</div>
            <p className="text-xs text-gray-500 mt-1 leading-relaxed">
              Skips synthetic corruption. Directly repairs pre-existing defects in your uploaded CSV (Raw → Remediated) and generates a downloadable cleaned file.
            </p>
          </div>
        </button>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg flex items-start gap-3">
          <AlertCircle size={20} className="mt-0.5 shrink-0" />
          <p className="text-sm leading-relaxed">{error}</p>
        </div>
      )}

      {isLoadingOptions ? (
        <div className="bg-white p-12 rounded-xl border border-gray-200 shadow-sm flex flex-col items-center justify-center">
          <Loader2 size={32} className="text-blue-600 animate-spin mb-4" />
          <p className="text-sm text-gray-500">Loading configuration options...</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
          {/* Left Column */}
          <div className="xl:col-span-2 space-y-6">
            {/* Target Variable */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 flex items-center gap-2 mb-4">
                <Settings2 size={16} className="text-gray-400" />
                Target Variable
              </h3>
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Select Target Column</label>
                <select
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  disabled={isSubmitting}
                  className="w-full sm:w-1/2 p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                >
                  <option value="">-- Select Target --</option>
                  {allColumns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-gray-500 mt-2">The supervised classification label column to predict.</p>
              </div>
            </div>

            {runMode === 'direct' ? (
              <div className="bg-emerald-50/40 p-6 rounded-xl border border-emerald-200 shadow-sm">
                <h3 className="text-sm font-semibold text-emerald-900 mb-2">1. Existing Dataset Quality Snapshot</h3>
                <p className="text-xs text-emerald-800 mb-4">
                  No artificial corruption will be injected. Remediation will be trained strictly on the 80% training split and evaluated on the raw held-out test observations.
                </p>
                <div className="grid grid-cols-3 gap-3 text-center">
                  <div className="bg-white p-3 rounded-lg border border-emerald-100">
                    <div className="text-xs text-gray-500">Missing Cells</div>
                    <div className="text-lg font-bold text-gray-900">{profile.missing_values.total_missing}</div>
                  </div>
                  <div className="bg-white p-3 rounded-lg border border-emerald-100">
                    <div className="text-xs text-gray-500">Duplicate Rows</div>
                    <div className="text-lg font-bold text-gray-900">{profile.duplicates}</div>
                  </div>
                  <div className="bg-white p-3 rounded-lg border border-emerald-100">
                    <div className="text-xs text-gray-500">IQR Outliers</div>
                    <div className="text-lg font-bold text-gray-900">{outlierCount}</div>
                  </div>
                </div>
              </div>
            ) : (
              /* Quality Degradation */
              <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
                <h3 className="text-sm font-semibold text-gray-900 mb-4">1. Controlled Data Quality Degradation</h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                  <div>
                    <label className="block text-xs font-medium text-gray-700 mb-1">Data Quality Problem</label>
                    <select
                      value={corruptionType}
                      onChange={(e) => setCorruptionType(e.target.value)}
                      disabled={isSubmitting}
                      className="w-full p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                    >
                      {options.corruptions.map((opt) => (
                        <option key={opt} value={opt}>
                          {CORRUPTION_LABELS[opt] || opt}
                        </option>
                      ))}
                    </select>
                    <p className="text-xs text-gray-500 mt-2">
                      {corruptionType === 'MissingValues' && 'Randomly masks non-target feature cells with NaN.'}
                      {corruptionType === 'Outliers' && 'Perturbs numerical features by ±5.0× standard deviation.'}
                      {corruptionType === 'DuplicateRecords' && 'Replicates observations to simulate redundant ingestion bias.'}
                      {corruptionType === 'MislabeledData' && 'Flips training target labels to simulate annotation noise.'}
                      {corruptionType === 'ClassImbalance' && 'Drops minority-class training instances to create skew.'}
                      {corruptionType === 'None' && 'Leaves dataset completely clean.'}
                    </p>
                  </div>

                  <div className={corruptionType === 'None' || executionScope === 'severity_sweep' ? 'opacity-50' : ''}>
                    <label className="block text-xs font-medium text-gray-700 mb-1 flex justify-between">
                      <span>Severity Tier / Rate</span>
                      <span className="text-blue-600 font-semibold">{(corruptionSeverity * 100).toFixed(0)}%</span>
                    </label>
                    <div className="flex gap-2 mb-2">
                      {SEVERITY_TIERS.map((tier) => (
                        <button
                          key={tier.label}
                          type="button"
                          disabled={isSubmitting || corruptionType === 'None' || executionScope === 'severity_sweep'}
                          onClick={() => setCorruptionSeverity(tier.value)}
                          className={`flex-1 py-1 px-2 rounded text-xs font-medium border transition-colors ${
                            Math.abs(corruptionSeverity - tier.value) < 0.001
                              ? 'bg-blue-600 text-white border-blue-600'
                              : 'bg-gray-50 text-gray-700 border-gray-200 hover:bg-gray-100'
                          }`}
                        >
                          {tier.label.split(' ')[0]}
                        </button>
                      ))}
                    </div>
                    <input
                      type="range"
                      min="0.05"
                      max="0.90"
                      step="0.05"
                      value={corruptionSeverity}
                      onChange={(e) => setCorruptionSeverity(parseFloat(e.target.value))}
                      disabled={isSubmitting || corruptionType === 'None' || executionScope === 'severity_sweep'}
                      className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-blue-600 disabled:cursor-not-allowed"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      {executionScope === 'severity_sweep'
                        ? 'Severity Sweep automatically tests Low (10%), Medium (30%), and High (50%).'
                        : 'Select Low / Medium / High presets or drag for custom severity.'}
                    </p>
                  </div>
                </div>
              </div>
            )}

            {/* Remediation Strategy */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 mb-4">2. Remediation Strategy</h3>
              <div className={executionScope === 'strategy_sweep' ? 'opacity-50' : ''}>
                <label className="block text-xs font-medium text-gray-700 mb-1">Algorithmic Fix</label>
                <select
                  value={remediationStrategy}
                  onChange={(e) => setRemediationStrategy(e.target.value)}
                  disabled={isSubmitting || (runMode === 'controlled' && corruptionType === 'None') || executionScope === 'strategy_sweep'}
                  className="w-full sm:w-2/3 p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                >
                  {validRemediations.map((opt) => (
                    <option key={opt} value={opt}>
                      {REMEDIATION_LABELS[opt] || opt}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-gray-500 mt-2">
                  {executionScope === 'strategy_sweep'
                    ? 'Strategy Comparison Sweep will execute all compatible remediation strategies for this DQ problem.'
                    : runMode === 'direct'
                    ? 'Use Auto-Remediate to repair all detected defects sequentially, or choose a targeted algorithm.'
                    : 'Only remediation strategies compatible with the selected data quality defect are enabled.'}
                </p>
              </div>
            </div>

            {/* Machine Learning Model */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 mb-4">3. Machine Learning Model & Execution Scope</h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                <div className={executionScope === 'model_sweep' ? 'opacity-50' : ''}>
                  <label className="block text-xs font-medium text-gray-700 mb-1">Classifier Architecture</label>
                  <select
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    disabled={isSubmitting || executionScope === 'model_sweep'}
                    className="w-full p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                  >
                    {options.models.map((opt) => (
                      <option key={opt} value={opt}>
                        {MODEL_LABELS[opt] || opt.replace('_', ' ').toUpperCase()}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-gray-700 mb-1">Random Seed (Reproducibility)</label>
                  <input
                    type="number"
                    value={randomSeed}
                    onChange={(e) => setRandomSeed(parseInt(e.target.value) || 42)}
                    disabled={isSubmitting}
                    className="w-full p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                  />
                </div>
              </div>

              {runMode === 'controlled' && corruptionType !== 'None' && (
                <div className="mt-5 pt-5 border-t border-gray-100">
                  <label className="block text-xs font-medium text-gray-700 mb-2">Execution Scope (Optional Paper Benchmark Sweep)</label>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {[
                      { id: 'single', title: 'Single Research Run', desc: 'Execute the exact configuration above' },
                      { id: 'severity_sweep', title: 'Severity Sweep (Low / Med / High)', desc: 'Runs 10%, 30%, 50% & opens Severity Chart' },
                      { id: 'model_sweep', title: 'All 5 Models Benchmark', desc: 'Runs LR, DT, RF, SVM, XGBoost & opens Model Chart' },
                      { id: 'strategy_sweep', title: 'Compare All Strategies', desc: 'Runs all remediations + McNemar p-value test' },
                    ].map((scope) => (
                      <button
                        key={scope.id}
                        type="button"
                        disabled={isSubmitting}
                        onClick={() => setExecutionScope(scope.id as ExecutionScope)}
                        className={`p-3 rounded-lg border text-left transition-colors ${
                          executionScope === scope.id
                            ? 'bg-blue-50 border-blue-400 text-blue-900'
                            : 'bg-gray-50 border-gray-200 text-gray-700 hover:bg-gray-100'
                        }`}
                      >
                        <div className="text-xs font-semibold">{scope.title}</div>
                        <div className="text-[11px] text-gray-500 mt-0.5">{scope.desc}</div>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Summary & Execution */}
          <div className="space-y-6">
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm sticky top-8">
              <h3 className="text-sm font-semibold text-gray-900 mb-4 border-b border-gray-100 pb-3">Experiment Summary</h3>

              <div className="space-y-3.5 mb-8">
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-0.5">Mode</span>
                  <span className={`inline-block text-xs font-semibold px-2 py-0.5 rounded ${runMode === 'direct' ? 'bg-emerald-100 text-emerald-800' : 'bg-blue-100 text-blue-800'}`}>
                    {runMode === 'direct' ? 'Direct Remediation (Raw → Clean)' : 'Controlled Benchmark (3-Stream)'}
                  </span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-0.5">Dataset</span>
                  <span className="block text-sm font-medium text-gray-900 truncate" title={fileName}>
                    {fileName}
                  </span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-0.5">Target</span>
                  <span className="block text-sm font-medium text-gray-900">{targetColumn || 'Not Selected'}</span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-0.5">DQ Problem</span>
                  <span className="block text-sm font-medium text-gray-900">
                    {runMode === 'direct'
                      ? 'Pre-existing Dataset Defects'
                      : `${CORRUPTION_LABELS[corruptionType] || corruptionType}${
                          corruptionType !== 'None' && executionScope !== 'severity_sweep'
                            ? ` (${(corruptionSeverity * 100).toFixed(0)}%)`
                            : ''
                        }`}
                  </span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-0.5">Remediation</span>
                  <span className="block text-sm font-medium text-gray-900">
                    {executionScope === 'strategy_sweep'
                      ? 'All Compatible Strategies'
                      : REMEDIATION_LABELS[remediationStrategy] || remediationStrategy}
                  </span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-0.5">Model</span>
                  <span className="block text-sm font-medium text-gray-900">
                    {executionScope === 'model_sweep' ? 'All 5 Classifiers' : MODEL_LABELS[modelName] || modelName}
                  </span>
                </div>
              </div>

              <div className="pt-4 border-t border-gray-100">
                <button
                  onClick={handleSubmit}
                  disabled={!isFormValid || isSubmitting}
                  className={`w-full flex items-center justify-center gap-2 text-white px-4 py-3 rounded-lg font-medium transition-colors focus:ring-4 disabled:opacity-50 disabled:cursor-not-allowed ${
                    runMode === 'direct'
                      ? 'bg-emerald-600 hover:bg-emerald-700 focus:ring-emerald-500/20'
                      : 'bg-blue-600 hover:bg-blue-700 focus:ring-blue-500/20'
                  }`}
                >
                  {isSubmitting ? (
                    <>
                      <Loader2 size={18} className="animate-spin" />
                      {progressText || 'Executing Run...'}
                    </>
                  ) : (
                    <>
                      <Play size={18} />
                      {runMode === 'direct'
                        ? 'Remediate & Evaluate Dataset'
                        : executionScope === 'single'
                        ? 'Run Research Pipeline'
                        : 'Run Benchmark Sweep'}
                    </>
                  )}
                </button>
                <p className="text-xs text-center text-gray-500 mt-3 leading-relaxed">
                  {runMode === 'direct'
                    ? 'Evaluates Raw vs. Remediated streams and prepares a cleaned CSV download.'
                    : 'Executes grouped Baseline, Corrupted, and Remediated workflows.'}
                  <span className="block text-[11px] text-gray-400 mt-1">
                    Note: Training 3 pipelines + SHAP takes ~3–15s (or ~30s on Render free tier wake-up).
                  </span>
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
