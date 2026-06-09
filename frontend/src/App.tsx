import { useEffect, useMemo, useState } from "react";
import { Bot, FlaskConical, Images, Layers3, Search, ServerCog } from "lucide-react";
import { AgentChat } from "./pages/AgentChat";
import { Album } from "./pages/Album";
import { Experiments } from "./pages/Experiments";
import { Gallery } from "./pages/Gallery";
import { SearchPage } from "./pages/Search";
import { api, ImageAsset, ModelHealth } from "./api/client";

type Tab = "gallery" | "search" | "agent" | "album" | "experiments";

const tabs = [
  { key: "gallery" as const, label: "图库", icon: Images },
  { key: "search" as const, label: "检索", icon: Search },
  { key: "agent" as const, label: "Agent", icon: Bot },
  { key: "album" as const, label: "相册", icon: Layers3 },
  { key: "experiments" as const, label: "实验", icon: FlaskConical },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("gallery");
  const [images, setImages] = useState<ImageAsset[]>([]);
  const [total, setTotal] = useState(0);
  const [modelHealth, setModelHealth] = useState<ModelHealth | null>(null);
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState<string>("");

  async function refresh() {
    const [imageResponse, modelResponse] = await Promise.all([api.listImages(), api.modelHealth()]);
    setImages(imageResponse.items);
    setTotal(imageResponse.total);
    setModelHealth(modelResponse);
  }

  useEffect(() => {
    refresh().catch((error) => setNotice(error.message));
  }, []);

  const activeTitle = useMemo(() => tabs.find((item) => item.key === tab)?.label ?? "图库", [tab]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">VV</div>
          <div>
            <strong>VisionVault</strong>
            <span>Agent</span>
          </div>
        </div>
        <nav className="nav-list">
          {tabs.map((item) => {
            const Icon = item.icon;
            return (
              <button key={item.key} className={tab === item.key ? "nav-item active" : "nav-item"} onClick={() => setTab(item.key)}>
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">本地多模态图像检索系统</p>
            <h1>{activeTitle}</h1>
          </div>
          <div className="status-strip">
            <div className="status-item">
              <Images size={16} />
              <span>{total} 张图片</span>
            </div>
            <div className={modelHealth?.ready ? "status-item ok" : "status-item warn"}>
              <ServerCog size={16} />
              <span>{modelHealth?.ready ? "模型就绪" : "缺少权重"}</span>
            </div>
          </div>
        </header>

        {modelHealth && !modelHealth.ready && (
          <section className="model-warning">
            <strong>模型权重未就绪</strong>
            <span>CLIP/BLIP 相关检索会返回明确错误。请按 README 放置本地模型目录。</span>
            <code>{modelHealth.missing_paths.join(" | ")}</code>
          </section>
        )}
        {notice && <section className="notice">{notice}</section>}

        {tab === "gallery" && (
          <Gallery images={images} loading={loading} setLoading={setLoading} refresh={refresh} setNotice={setNotice} />
        )}
        {tab === "search" && <SearchPage images={images} refresh={refresh} setNotice={setNotice} />}
        {tab === "agent" && <AgentChat setNotice={setNotice} />}
        {tab === "album" && <Album setNotice={setNotice} />}
        {tab === "experiments" && <Experiments setNotice={setNotice} />}
      </main>
    </div>
  );
}

