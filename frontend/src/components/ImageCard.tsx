import { ImageAsset, api } from "../api/client";
import { Trash2 } from "lucide-react";

type Props = {
  image: ImageAsset;
  selected?: boolean;
  onSelect?: (image: ImageAsset) => void;
  onDelete?: (image: ImageAsset) => void;
};

export function ImageCard({ image, selected = false, onSelect, onDelete }: Props) {
  return (
    <article className={selected ? "image-card selected" : "image-card"} onClick={() => onSelect?.(image)}>
      <div className="thumb-frame">
        {image.thumbnail_url ? <img src={api.resolveUrl(image.thumbnail_url)} alt={image.filename} /> : <div className="empty-thumb" />}
        {onDelete && (
          <button
            className="delete-image-btn"
            title="删除图片"
            aria-label={`删除 ${image.filename}`}
            onClick={(event) => {
              event.stopPropagation();
              onDelete(image);
            }}
          >
            <Trash2 size={16} />
          </button>
        )}
      </div>
      <div className="image-meta">
        <strong title={image.filename}>{image.filename}</strong>
        <span>
          {image.width ?? "-"} x {image.height ?? "-"}
        </span>
      </div>
      {image.score != null && <div className="score">score {image.score.toFixed(3)}</div>}
      {image.caption && <p className="caption">{image.caption}</p>}
      {image.dominant_colors && image.dominant_colors.length > 0 && (
        <div className="swatches">
          {image.dominant_colors.slice(0, 5).map((color) => (
            <span key={color} title={color} style={{ backgroundColor: color }} />
          ))}
        </div>
      )}
      {image.explain && <p className="explain">{image.explain}</p>}
    </article>
  );
}
