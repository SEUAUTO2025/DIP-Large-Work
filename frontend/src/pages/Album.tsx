import { RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { AlbumCluster, api } from "../api/client";
import { ResultGrid } from "../components/ResultGrid";

type Props = {
  setNotice: (message: string) => void;
};

export function Album({ setNotice }: Props) {
  const [albums, setAlbums] = useState<AlbumCluster[]>([]);
  const [loading, setLoading] = useState(false);

  async function load() {
    setLoading(true);
    setNotice("");
    try {
      const response = await api.clusters();
      setAlbums(response.albums);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "相册聚类失败");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  return (
    <section className="wide-panel only">
      <div className="panel-heading">
        <h2>自动相册</h2>
        <button className="ghost-btn" onClick={load} disabled={loading}>
          <RefreshCw size={17} />
          重新聚类
        </button>
      </div>
      {loading ? (
        <div className="empty-state">正在根据 CLIP 向量生成自动相册，请稍候...</div>
      ) : albums.length === 0 ? (
        <div className="empty-state">暂无可聚类的 CLIP 向量，请先构建索引</div>
      ) : (
        <div className="album-list">
          {albums.map((album) => (
            <section key={album.cluster_id} className="album-section">
              <div className="panel-heading compact">
                <h3>{album.title}</h3>
                <span>{album.count} 张</span>
              </div>
              <ResultGrid results={album.items} />
            </section>
          ))}
        </div>
      )}
    </section>
  );
}
