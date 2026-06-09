import { Download, Play } from "lucide-react";
import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, ExperimentSummary } from "../api/client";

type Props = {
  setNotice: (message: string) => void;
};

export function Experiments({ setNotice }: Props) {
  const [summary, setSummary] = useState<ExperimentSummary | null>(null);
  const [loading, setLoading] = useState(false);

  async function load() {
    try {
      setSummary(await api.experimentSummary());
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "实验结果读取失败");
    }
  }

  async function run() {
    setLoading(true);
    setNotice("");
    try {
      const response = await api.runExperiment(30, 10);
      setSummary({ available: true, result: response.result });
      setNotice(`实验导出：${Object.values(response.exports).join(" | ")}`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "实验运行失败");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  const metrics = summary?.result?.summary
    ? [
        { name: "R@1", value: summary.result.summary.recall_at_1 },
        { name: "R@5", value: summary.result.summary.recall_at_5 },
        { name: "R@10", value: summary.result.summary.recall_at_10 },
        { name: "mAP", value: summary.result.summary.map },
        { name: "MRR", value: summary.result.summary.mrr },
      ]
    : [];

  return (
    <section className="wide-panel only">
      <div className="panel-heading">
        <div>
          <h2>COCO 2017 实验</h2>
          <span>Recall@K / mAP / MRR / latency</span>
        </div>
        <div className="button-row">
          <button className="primary-btn" onClick={run} disabled={loading}>
            <Play size={17} />
            运行实验
          </button>
          <a className="ghost-btn" href={`${api.apiBase}/api/experiments/exports`} target="_blank" rel="noreferrer">
            <Download size={17} />
            查看导出
          </a>
        </div>
      </div>

      {!summary?.available && <div className="empty-state">{summary?.message ?? "暂无实验结果"}</div>}

      {metrics.length > 0 && (
        <>
          <div className="metric-grid">
            {metrics.map((metric) => (
              <div className="metric-card" key={metric.name}>
                <span>{metric.name}</span>
                <strong>{Number(metric.value ?? 0).toFixed(3)}</strong>
              </div>
            ))}
            <div className="metric-card">
              <span>Avg Latency</span>
              <strong>{Number(summary?.result?.summary.avg_latency_ms ?? 0).toFixed(1)} ms</strong>
            </div>
          </div>
          <div className="chart-panel">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={metrics}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Bar dataKey="value" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </section>
  );
}

