import { Fragment } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Database,
  AlertCircle,
  Wand2,
  BarChart3,
  Binary,
  FlaskConical,
  Sparkles,
  ShieldCheck,
  Cpu,
} from 'lucide-react';

export default function OverviewPage() {
  const workflowSteps = [
    { step: '01', icon: Database, label: 'Dataset Profile', desc: 'Upload CSV & detect defects' },
    { step: '02', icon: AlertCircle, label: 'Quality Defect', desc: 'Missing, Outliers, Dups, Labels, Skew' },
    { step: '03', icon: Wand2, label: 'Remediation', desc: 'Impute, Clip, Dedup, Relabel, SMOTE' },
    { step: '04', icon: Binary, label: 'ML Evaluation', desc: 'LR, DT, RF, SVM, XGBoost (80:20)' },
    { step: '05', icon: BarChart3, label: 'Stats & SHAP', desc: "McNemar's test & feature shift" },
  ];

  const capabilities = [
    { label: '5 DQ Defect Categories', tone: 'bg-red-50 text-red-700 border-red-200' },
    { label: '14 Remediation Strategies', tone: 'bg-emerald-50 text-emerald-700 border-emerald-200' },
    { label: '5 Supervised Classifiers', tone: 'bg-blue-50 text-blue-700 border-blue-200' },
    { label: "McNemar's Test (α = 0.05)", tone: 'bg-indigo-50 text-indigo-700 border-indigo-200' },
    { label: '3-Stream SHAP Explainability', tone: 'bg-slate-100 text-slate-700 border-slate-200' },
  ];

  return (
    <div className="space-y-8 animate-in fade-in duration-500 pb-8">
      {/* Hero Section */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-xs overflow-hidden">
        <div className="h-1.5 bg-gradient-to-r from-blue-600 via-indigo-600 to-emerald-500" />
        <div className="p-6 sm:p-8">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 border border-blue-100 text-blue-700 text-xs font-semibold mb-4">
            <FlaskConical size={14} /> Research Evaluation Platform
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight mb-3">
            Evaluating Data Quality Remediation for Machine Learning on Tabular Data
          </h1>
          <p className="text-slate-600 max-w-3xl leading-relaxed text-sm sm:text-base">
            A systematic experimental workbench for measuring how real-world data defects degrade supervised classifiers and verifying which algorithmic cleaning strategies genuinely recover predictive accuracy without data leakage.
          </p>

          <div className="flex flex-wrap gap-2 mt-5">
            {capabilities.map((cap) => (
              <span
                key={cap.label}
                className={`text-xs font-medium px-2.5 py-1 rounded-md border ${cap.tone}`}
              >
                {cap.label}
              </span>
            ))}
          </div>

          <div className="mt-7 flex flex-wrap gap-3">
            <Link
              to="/dataset"
              className="inline-flex items-center gap-2 bg-blue-600 text-white px-5 py-2.5 rounded-lg text-sm font-semibold hover:bg-blue-700 transition-colors shadow-xs"
            >
              Upload Dataset &amp; Start <ArrowRight size={17} />
            </Link>
            <Link
              to="/compare"
              className="inline-flex items-center gap-2 bg-white border border-slate-300 text-slate-700 px-5 py-2.5 rounded-lg text-sm font-semibold hover:bg-slate-50 transition-colors"
            >
              Explore Research Comparisons
            </Link>
            <Link
              to="/history"
              className="inline-flex items-center gap-2 bg-slate-100 text-slate-700 px-4 py-2.5 rounded-lg text-sm font-medium hover:bg-slate-200/70 transition-colors"
            >
              View Saved Runs
            </Link>
          </div>
        </div>
      </div>

      {/* Research Pipeline Strip */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-sm font-bold text-slate-800 uppercase tracking-wider">End-to-End Methodology</h2>
          <span className="text-xs text-slate-500">Leakage-Free 80:20 Stratified Pipeline</span>
        </div>
        <div className="flex flex-col md:flex-row items-stretch justify-between gap-3">
          {workflowSteps.map((step, idx) => {
            const Icon = step.icon;
            return (
              <Fragment key={step.step}>
                <div className="flex-1 bg-white p-5 rounded-xl border border-slate-200 shadow-xs flex flex-col items-center text-center hover:border-blue-300 hover:shadow-sm transition-all relative">
                  <span className="absolute top-3 left-3 text-[10px] font-bold text-slate-400 font-mono">
                    {step.step}
                  </span>
                  <div className="w-11 h-11 bg-blue-50 text-blue-600 rounded-xl flex items-center justify-center mb-3 mt-1 border border-blue-100">
                    <Icon size={22} />
                  </div>
                  <h3 className="font-semibold text-slate-900 text-sm mb-1">{step.label}</h3>
                  <p className="text-xs text-slate-500 leading-relaxed">{step.desc}</p>
                </div>
                {idx < workflowSteps.length - 1 && (
                  <div className="hidden md:flex items-center text-slate-300">
                    <ArrowRight size={18} />
                  </div>
                )}
              </Fragment>
            );
          })}
        </div>
      </div>

      {/* Dual Modes */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2.5 mb-3">
              <div className="p-2 rounded-lg bg-blue-50 text-blue-600 border border-blue-100">
                <FlaskConical size={18} />
              </div>
              <h3 className="font-bold text-slate-900">1. Controlled Benchmark Mode</h3>
            </div>
            <p className="text-sm text-slate-600 leading-relaxed">
              Starts from a clean dataset and injects controlled defects (Missing Values, Outliers, Duplicate Records, Mislabeled Data, or Class Imbalance) across <strong>Low (10%)</strong>, <strong>Medium (30%)</strong>, and <strong>High (50%)</strong> severities. Evaluates <strong>Baseline → Corrupted → Remediated</strong> side-by-side.
            </p>
          </div>
          <div className="mt-4 pt-4 border-t border-slate-100 text-xs text-slate-500 flex items-center gap-2">
            <Cpu size={14} className="text-blue-500" />
            Supports 1-click Severity, 5-Model, and Strategy Sweeps
          </div>
        </div>

        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2.5 mb-3">
              <div className="p-2 rounded-lg bg-emerald-50 text-emerald-600 border border-emerald-100">
                <Sparkles size={18} />
              </div>
              <h3 className="font-bold text-slate-900">2. Direct Remediation Mode</h3>
            </div>
            <p className="text-sm text-slate-600 leading-relaxed">
              Already have a corrupted real-world CSV? Upload it as-is without synthetic noise. Choose <strong>Auto-Remediate</strong> or a targeted cleaner to compare <strong>Raw → Remediated</strong> performance and download the cleaned CSV dataset.
            </p>
          </div>
          <div className="mt-4 pt-4 border-t border-slate-100 text-xs text-slate-500 flex items-center gap-2">
            <ShieldCheck size={14} className="text-emerald-600" />
            Train-fitted transformations prevent test-set data leakage
          </div>
        </div>
      </div>
    </div>
  );
}
