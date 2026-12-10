import { Link } from "react-router-dom";
import { catalogPaths, type Daolun as DaolunData } from "../api";
import { useCatalog } from "../catalog";

export function Daolun() {
  const { data } = useCatalog<DaolunData>(catalogPaths.daolun);
  return (
    <section>
      <h1 className="section-title">设定索引</h1>
      <ul>
        {data?.nodes
          .filter((node) => node.type !== "势力")
          .map((node) => (
            <li key={node.name}>
              <Link to={`/daolun/${encodeURIComponent(node.name)}`}>{node.name}</Link>
              {node.parent && <span> · 上级分类 {node.parent}</span>}
            </li>
          ))}
      </ul>
    </section>
  );
}
