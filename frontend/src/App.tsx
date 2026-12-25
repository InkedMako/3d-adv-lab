import { BrowserRouter as Router, NavLink, Routes, Route } from 'react-router-dom';
import { ConfigPage } from '@/pages/ConfigPage';
import { ExperimentPage } from '@/pages/ExperimentPage';
import { HistoryPage } from '@/pages/HistoryPage';

export default function App() {
  return (
    <Router>
      <header className="mast"><div>
        <NavLink to="/" className="brand"><img width="29" src="/favicon.svg" alt=""/>多模态检测实验室</NavLink>
        <nav><NavLink to="/">实验配置</NavLink><NavLink to="/experiment">实验运行</NavLink>
        <NavLink to="/history">历史记录</NavLink><a href="/viewer3d/" target="_blank" rel="noreferrer">3D 观察器 ↗</a></nav>
        <span>MVXNet</span>
      </div></header>
      <Routes>
        <Route path="/" element={<ConfigPage />} />
        <Route path="/experiment" element={<ExperimentPage />} />
        <Route path="/history" element={<HistoryPage />} />
      </Routes>
    </Router>
  );
}