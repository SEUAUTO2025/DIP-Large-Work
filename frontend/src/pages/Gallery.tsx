import { Download, RefreshCw, Upload, Wand2 } from "lucide-react";
import { Dispatch, SetStateAction, useRef } from "react";
import { api, ImageAsset } from "../api/client";
import { ResultGrid } from "../components/ResultGrid";

type Props = {
  images: ImageAsset[];
  loading: boolean;
  setLoading: Dispatch<SetStateAction<boolean>>;
  refresh: () => Promise<void>;
  setNotice: (message: string) => void;
};

export function Gallery({ images, loading, setLoading, refresh, setNotice }: Props) {
  const fileRef = useRef<HTMLInputElement | null>(null);

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setLoading(true);
    setNotice("");
    try {
      const response = await api.uploadImages(files);
      setNotice(response.message);
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "上传失败");
    } finally {
      setLoading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function buildIndex() {
    setLoading(true);
    setNotice("");
    try {
      const response = await api.buildIndex();
      setNotice(`索引完成：${response.indexed} 成功，${response.failed} 失败`);
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "索引构建失败");
    } finally {
      setLoading(false);
    }
  }

  async function deleteImage(image: ImageAsset) {
    const confirmed = window.confirm(`删除图片「${image.filename}」？此操作会同步删除原图、缩略图和特征文件。`);
    if (!confirmed) return;
    setLoading(true);
    setNotice("");
    try {
      const response = await api.deleteImage(image.id);
      setNotice(response.reindex_required ? "图片已删除。建议重新构建索引。" : "图片已删除。");
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "删除失败");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="page-grid">
      <div className="tool-panel">
        <div className="panel-heading">
          <h2>上传与索引</h2>
          <span>图片入库后再构建 CLIP/BLIP 索引</span>
        </div>
        <div className="upload-zone" onClick={() => fileRef.current?.click()}>
          <Upload size={28} />
          <strong>批量上传图片</strong>
          <span>JPG / PNG / WEBP / BMP</span>
          <input ref={fileRef} type="file" accept="image/*" multiple onChange={(event) => upload(event.target.files)} />
        </div>
        <div className="button-row">
          <button className="primary-btn" onClick={buildIndex} disabled={loading}>
            <Wand2 size={17} />
            构建索引
          </button>
          <button className="ghost-btn" onClick={() => refresh().catch((error) => setNotice(error.message))}>
            <RefreshCw size={17} />
            刷新
          </button>
          <a className="ghost-btn" href={`${api.apiBase}/api/experiments/exports`} target="_blank" rel="noreferrer">
            <Download size={17} />
            导出
          </a>
        </div>
      </div>

      <div className="wide-panel">
        <div className="panel-heading">
          <h2>图片库</h2>
          <span>{images.length} 张可见图片</span>
        </div>
        <ResultGrid results={images} onDelete={deleteImage} />
      </div>
    </section>
  );
}
