import "@fontsource/ma-shan-zheng/chinese-simplified-400.css";
import "@fontsource/noto-serif-sc/chinese-simplified-400.css";
import "@fontsource/noto-serif-sc/chinese-simplified-600.css";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api, catalogPaths, type Overview } from "./api";
import { prefetchCatalog } from "./catalog";
import { ThemeToggle, useTheme } from "./components/ThemeToggle";
import { Ask } from "./pages/Ask";
import { Biography } from "./pages/Biography";
import { Characters } from "./pages/Characters";
import { Daolun } from "./pages/Daolun";
import { DaoEntry } from "./pages/DaoEntry";
import { FactionPage } from "./pages/FactionPage";
import { Factions } from "./pages/Factions";
import { Events } from "./pages/Events";
import { Facts } from "./pages/Facts";
import { Home } from "./pages/Home";
import { Lineage } from "./pages/Lineage";
import { Person } from "./pages/Person";
import { Persons } from "./pages/Persons";
import "./styles.css";

function App() {
  const { theme, toggle } = useTheme();
  const [overview, setOverview] = useState<Overview | null>(null);
  useEffect(() => {
    api.overview().then(setOverview).catch(() => {});
  }, []);

  return (
    <BrowserRouter>
      <div className="sky" aria-hidden="true" />
      <header className="site-header">
        <div className="site-inner">
          <Link to="/" className="brand">
            InferAgent
          </Link>
          <nav>
            <NavLink to="/" end>首页</NavLink>
            <NavLink
              to="/characters"
              onPointerEnter={() => prefetchCatalog(catalogPaths.biographies)}
              onFocus={() => prefetchCatalog(catalogPaths.biographies)}
            >
              人物
            </NavLink>
            <NavLink
              to="/lineage"
              onPointerEnter={() => prefetchCatalog(catalogPaths.lineage)}
              onFocus={() => prefetchCatalog(catalogPaths.lineage)}
            >
              世系
            </NavLink>
            <NavLink
              to="/factions"
              onPointerEnter={() => prefetchCatalog(catalogPaths.factions)}
              onFocus={() => prefetchCatalog(catalogPaths.factions)}
            >
              势力
            </NavLink>
            <NavLink
              to="/daolun"
              onPointerEnter={() => prefetchCatalog(catalogPaths.daolun)}
              onFocus={() => prefetchCatalog(catalogPaths.daolun)}
            >
              道论
            </NavLink>
            <NavLink to="/events">大事</NavLink>
            <NavLink to="/ask">问道</NavLink>
          </nav>
          <ThemeToggle theme={theme} onToggle={toggle} />
        </div>
      </header>
      <main className="site-inner">
        <Routes>
          <Route path="/" element={<Home overview={overview} />} />
          <Route path="/characters" element={<Characters />} />
          <Route path="/biography/:name" element={<Biography />} />
          <Route path="/lineage" element={<Lineage />} />
          <Route path="/factions" element={<Factions />} />
          <Route path="/factions/:name" element={<FactionPage />} />
          <Route path="/daolun" element={<Daolun />} />
          <Route path="/daolun/:name" element={<DaoEntry />} />
          <Route path="/events" element={<Events />} />
          <Route path="/ask" element={<Ask />} />
          <Route path="/notes" element={<Facts overview={overview} />} />
          <Route path="/persons" element={<Persons />} />
          <Route path="/persons/:name" element={<Person />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      <footer className="site-footer site-inner">
        <p>
          笔记与词条由所导入的语料生成，并标注出处。
        </p>
        <p>
          <Link to="/notes">资料库：全部笔记</Link> · <Link to="/persons">人物索引</Link>
        </p>
      </footer>
    </BrowserRouter>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
