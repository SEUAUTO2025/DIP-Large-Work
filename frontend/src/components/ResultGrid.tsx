import { ImageAsset } from "../api/client";
import { ImageCard } from "./ImageCard";

type Props = {
  results: ImageAsset[];
  selectedId?: number;
  onSelect?: (image: ImageAsset) => void;
  onDelete?: (image: ImageAsset) => void;
};

export function ResultGrid({ results, selectedId, onSelect, onDelete }: Props) {
  if (results.length === 0) {
    return <div className="empty-state">暂无结果</div>;
  }
  return (
    <div className="result-grid">
      {results.map((image) => (
        <ImageCard key={image.id} image={image} selected={selectedId === image.id} onSelect={onSelect} onDelete={onDelete} />
      ))}
    </div>
  );
}
