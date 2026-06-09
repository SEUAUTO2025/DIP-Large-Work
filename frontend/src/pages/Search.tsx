import { ImageUp, Search } from "lucide-react";
import { FormEvent, useState } from "react";
import { api, ImageAsset } from "../api/client";
import { ResultGrid } from "../components/ResultGrid";

type Props = {
  images: ImageAsset[];
  refresh: () => Promise<void>;
  setNotice: (message: string) => void;
};

export function SearchPage({ images, refresh, setNotice }: Props) {
  const [query, setQuery] = useState("blue ocean sunset");
  const [selected, setSelected] = useState<ImageAsset | null>(images[0] ?? null);
  const [results, setResults] = useState<ImageAsset[]>([]);
  const [latency, setLatency] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setNotice("");
    try {
      const response = await api.textSearch(query, 12);
      setResults(response.results);
      setLatency(response.latency_ms);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "检索失败");
    } finally {
      setLoading(false);
    }
  }

  async function imageSearch() {
    if (!selected) return;
    setLoading(true);
    setNotice("");
    try {
      const response = await api.imageSearch(selected.id, 12);
      setResults(response.results);
      setLatency(response.latency_ms);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "以图搜图失败");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="page-grid">
      <div className="tool-panel">
        <div className="panel-heading">
          <h2>文本搜图</h2>
          <span>CLIP + caption BM25 + 颜色意图</span>
        </div>
        <form className="stack" onSubmit={submit}>
          <textarea value={query} onChange={(event) => setQuery(event.target.value)} rows={5} />
          <button className="primary-btn" disabled={loading || !query.trim()}>
            <Search size={17} />
            搜索
          </button>
        </form>

        <div className="panel-heading compact">
          <h2>以图搜图</h2>
          <span>选择图库图片作为 query</span>
        </div>
        <select
          value={selected?.id ?? ""}
          onChange={(event) => setSelected(images.find((image) => image.id === Number(event.target.value)) ?? null)}
        >
          <option value="">选择图片</option>
          {images.map((image) => (
            <option key={image.id} value={image.id}>
              #{image.id} {image.filename}
            </option>
          ))}
        </select>
        <button className="ghost-btn full" onClick={imageSearch} disabled={!selected || loading}>
          <ImageUp size={17} />
          查找相似图片
        </button>
        <button className="ghost-btn full" onClick={() => refresh().catch((error) => setNotice(error.message))}>
          刷新图库
        </button>
      </div>

      <div className="wide-panel">
        <div className="panel-heading">
          <h2>检索结果</h2>
          <span>{latency == null ? "等待查询" : `${latency.toFixed(1)} ms`}</span>
        </div>
        <ResultGrid results={results} />
      </div>
    </section>
  );
}

