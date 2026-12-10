import { Link } from "react-router-dom";
import type { Overview } from "../api";

export function Home({ overview }: { overview: Overview | null }) {
  return (
    <section className="home">
      <h1 className="brand-title">InferAgent</h1>
      <p>从长篇叙事语料提取笔记，浏览实体关系，按出处查证问题。</p>
      {overview && <p>已生成 {overview.notes} 条笔记，覆盖 {overview.persons} 个人物。</p>}
      <nav aria-label="知识库入口">
        <Link to="/notes">浏览笔记</Link> · <Link to="/ask">查证问题</Link>
      </nav>
    </section>
  );
}
