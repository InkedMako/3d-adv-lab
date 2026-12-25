import { KittiPanel } from '@/components/KittiPanel';
import { useEffect, useState } from 'react';

import { getHistory, getHistoryDetail, ExperimentResult } from '@/api/experiment';
import { Clock, Image, Layers, CheckCircle, XCircle, BarChart3, X, Calendar, Target, Shield } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

// 详情模态框组件
function DetailModal({ result, onClose }: { result: ExperimentResult | null; onClose: () => void }) {
  if (!result) return null;

  // 准备置信度图表数据
  const chartData = [
    { name: '原始', value: result.predictions.original?.confidence || 0, color: '#435766' },
    { name: '攻击后', value: result.predictions.attacked?.confidence || 0, color: '#d14b2b' },
    { name: '防御后', value: result.predictions.defended?.confidence || 0, color: '#357861' },
  ];

  return (
    <div 
      className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="bg-white rounded-2xl max-w-5xl w-full max-h-[90vh] overflow-y-auto border border-stone-200 shadow-2xl">
        {/* 模态框头部 */}
        <div className="sticky top-0 bg-white border-b border-stone-200 px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full bg-stone-100 flex items-center justify-center">
              <Target className="w-5 h-5 text-stone-800" />
            </div>
            <div>
              <h2 className="text-xl font-bold">实验详情</h2>
              <p className="text-sm text-stone-600">样本 {result.sample_id}</p>
            </div>
          </div>
          <button 
            onClick={onClose}
            className="w-10 h-10 rounded-full bg-stone-100 hover:bg-red-500/20 flex items-center justify-center transition-colors"
          >
            <X className="w-5 h-5 text-stone-600 hover:text-red-700" />
          </button>
        </div>

        {/* 模态框内容 */}
        <div className="p-6 space-y-6">
          {/* 基本信息 */}
          <div className="bg-stone-100 rounded-lg p-5 border border-stone-200">
            <div className="flex items-center gap-2 mb-4">
              <Calendar className="w-5 h-5 text-stone-800" />
              <h3 className="text-lg font-semibold">实验参数</h3>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
              <div className="bg-white rounded-lg p-3">
                <div className="text-stone-600 mb-1">样本编号</div>
                <div className="text-stone-800 font-medium">{result.sample_id}</div>
              </div>
              <div className="bg-white rounded-lg p-3">
                <div className="text-stone-600 mb-1">实验时间</div>
                <div className="text-stone-800 font-medium">{result.timestamp || result.id.split('_').slice(-2).join('_')}</div>
              </div>
              <div className="bg-white rounded-lg p-3">
                <div className="text-stone-600 mb-1">攻击方法</div>
                <div className="text-stone-800 font-medium">{result.attack_method}</div>
              </div>
              <div className="bg-white rounded-lg p-3">
                <div className="text-stone-600 mb-1">防御方法</div>
                <div className="text-stone-800 font-medium">{result.defense_method}</div>
              </div>
            </div>
          </div>

          <KittiPanel result={result} />
          {/* 置信度分析 */}
          <div className="bg-stone-100 rounded-lg p-5 border border-stone-200">
            <div className="flex items-center gap-2 mb-4">
              <BarChart3 className="w-5 h-5 text-stone-800" />
              <h3 className="text-lg font-semibold">置信度分析</h3>
            </div>
            
            <div className="grid md:grid-cols-3 gap-4 mb-6">
              <div className="bg-gradient-to-br from-cyan-500/20 to-transparent rounded-lg p-5 text-center border border-stone-200">
                <div className="text-sm text-stone-600 mb-2">原始识别</div>
                <div className="text-3xl font-bold text-stone-800 mb-1">{result.predictions.original?.class || '-'}</div>
                <div className="text-lg text-stone-900">{((result.predictions.original?.confidence || 0) * 100).toFixed(1)}%</div>
              </div>
              <div className="bg-gradient-to-br from-red-500/20 to-transparent rounded-lg p-5 text-center border border-red-500/30">
                <div className="text-sm text-stone-600 mb-2">攻击后识别</div>
                <div className="text-3xl font-bold text-red-700 mb-1">{result.predictions.attacked?.class || '-'}</div>
                <div className="text-lg text-stone-900">{((result.predictions.attacked?.confidence || 0) * 100).toFixed(1)}%</div>
              </div>
              <div className="bg-gradient-to-br from-green-500/20 to-transparent rounded-lg p-5 text-center border border-green-500/30">
                <div className="text-sm text-stone-600 mb-2">防御后识别</div>
                <div className="text-3xl font-bold text-emerald-700 mb-1">{result.predictions.defended?.class || '-'}</div>
                <div className="text-lg text-stone-900">{((result.predictions.defended?.confidence || 0) * 100).toFixed(1)}%</div>
              </div>
            </div>

            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e4e1" />
                <XAxis dataKey="name" stroke="#888" />
                <YAxis domain={[0, 1]} stroke="#888" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#fff', border: '1px solid #435766', borderRadius: '8px' }}
                  formatter={(value: number) => `${(value * 100).toFixed(1)}%`}
                />
                <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                  {chartData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* 图像对比 */}
          <div className="bg-stone-100 rounded-lg p-5 border border-stone-200">
            <div className="flex items-center gap-2 mb-4">
              <Image className="w-5 h-5 text-stone-800" />
              <h3 className="text-lg font-semibold">图像对比</h3>
            </div>
            <div className="grid md:grid-cols-3 gap-4">
              <div className="bg-white rounded-lg p-3 border border-cyan-500/10">
                <div className="text-sm text-stone-800 mb-2 text-center font-medium">原始</div>
                {result.images.original ? (
                  <img
                    src={`/files/${result.images.original}`}
                    alt="原始"
                    className="w-full rounded-lg"
                  />
                ) : (
                  <div className="text-stone-600 text-center py-8">暂无图像</div>
                )}
              </div>
              <div className="bg-white rounded-lg p-3 border border-red-500/10">
                <div className="text-sm text-red-700 mb-2 text-center font-medium">攻击后</div>
                {result.images.attacked ? (
                  <img
                    src={`/files/${result.images.attacked}`}
                    alt="攻击后"
                    className="w-full rounded-lg"
                  />
                ) : (
                  <div className="text-stone-600 text-center py-8">暂无图像</div>
                )}
              </div>
              <div className="bg-white rounded-lg p-3 border border-green-500/10">
                <div className="text-sm text-emerald-700 mb-2 text-center font-medium">防御后</div>
                {result.images.defended ? (
                  <img
                    src={`/files/${result.images.defended}`}
                    alt="防御后"
                    className="w-full rounded-lg"
                  />
                ) : (
                  <div className="text-stone-600 text-center py-8">暂无图像</div>
                )}
              </div>
            </div>
          </div>

          {/* BEV对比 */}
          <div className="bg-stone-100 rounded-lg p-5 border border-stone-200">
            <div className="flex items-center gap-2 mb-4">
              <Layers className="w-5 h-5 text-stone-800" />
              <h3 className="text-lg font-semibold">BEV对比</h3>
            </div>
            <div className="grid md:grid-cols-3 gap-4">
              <div className="bg-white rounded-lg p-3 border border-cyan-500/10">
                <div className="text-sm text-stone-800 mb-2 text-center font-medium">原始</div>
                {result.bevs.original ? (
                  <img
                    src={`/files/${result.bevs.original}`}
                    alt="原始BEV"
                    className="w-full rounded-lg"
                  />
                ) : (
                  <div className="text-stone-600 text-center py-8">暂无BEV</div>
                )}
              </div>
              <div className="bg-white rounded-lg p-3 border border-red-500/10">
                <div className="text-sm text-red-700 mb-2 text-center font-medium">攻击后</div>
                {result.bevs.attacked ? (
                  <img
                    src={`/files/${result.bevs.attacked}`}
                    alt="攻击后BEV"
                    className="w-full rounded-lg"
                  />
                ) : (
                  <div className="text-stone-600 text-center py-8">暂无BEV</div>
                )}
              </div>
              <div className="bg-white rounded-lg p-3 border border-green-500/10">
                <div className="text-sm text-emerald-700 mb-2 text-center font-medium">防御后</div>
                {result.bevs.defended ? (
                  <img
                    src={`/files/${result.bevs.defended}`}
                    alt="防御后BEV"
                    className="w-full rounded-lg"
                  />
                ) : (
                  <div className="text-stone-600 text-center py-8">暂无BEV</div>
                )}
              </div>
            </div>
          </div>

          {/* 综合对比图 */}
          {result.images.comparison && (
            <div className="bg-stone-100 rounded-lg p-5 border border-stone-200">
              <h3 className="text-lg font-semibold mb-4">综合对比图</h3>
              <img
                src={`/files/${result.images.comparison}`}
                alt="综合对比"
                className="w-full rounded-lg"
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function HistoryPage() {

  const [history, setHistory] = useState<ExperimentResult[]>([]);
  const [selectedResult, setSelectedResult] = useState<ExperimentResult | null>(null);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [showModal, setShowModal] = useState(false);

  useEffect(() => {
    setLoading(true);
    getHistory()
      .then((data) => {
        // 按时间排序（最新在前）
        const sorted = [...data].sort((a, b) => {
          // 从id中提取时间戳 (格式: sampleid_YYYYMMDD_HHMMSS)
          const timeA = extractTimestamp(a.id, a.timestamp);
          const timeB = extractTimestamp(b.id, b.timestamp);
          return timeB - timeA; // 最新的在前
        });
        setHistory(sorted);
      })
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  // 从id或timestamp提取可比较的时间戳
  const extractTimestamp = (id: string, timestamp: string): number => {
    if (timestamp) {
      const clean = timestamp.replace(/-/g, '').replace(/_/g, '').replace(/:/g, '').replace(/ /g, '');
      const parsed = Number(clean.replace(/\D/g, "").slice(0,14));
      if (!isNaN(parsed)) return parsed;
    }
    const idParts = id.split('_');
    const datePart = idParts[idParts.length - 2];
    const timePart = idParts[idParts.length - 1];
    if (datePart && timePart && /^\d+$/.test(datePart) && /^\d+$/.test(timePart)) {
      return parseInt(datePart + timePart);
    }
    return 0;
  };

  const handleSelect = async (id: string) => {
    const detail = await getHistoryDetail(id);
    setSelectedResult(detail);
    setShowModal(true);
  };

  const handleCloseModal = () => {
    setShowModal(false);
    setSelectedResult(null);
  };

  // 格式化显示时间
  const formatDisplayTime = (id: string, timestamp: string): string => {
    if (timestamp) {
      if (timestamp.includes('-') && timestamp.includes(':')) {
        return timestamp;
      }
      const parts = timestamp.split('_');
      if (parts.length === 2) {
        const date = parts[0];
        const time = parts[1];
        return `${date.slice(0, 4)}-${date.slice(4, 6)}-${date.slice(6, 8)} ${time.slice(0, 2)}:${time.slice(2, 4)}:${time.slice(4, 6)}`;
      }
      return timestamp;
    }
    const idParts = id.split('_');
    const datePart = idParts[idParts.length - 2];
    const timePart = idParts[idParts.length - 1];
    if (datePart && timePart && /^\d+$/.test(datePart) && /^\d+$/.test(timePart)) {
      return `${datePart.slice(0, 4)}-${datePart.slice(4, 6)}-${datePart.slice(6, 8)} ${timePart.slice(0, 2)}:${timePart.slice(2, 4)}:${timePart.slice(4, 6)}`;
    }
    return id;
  };

  const rows = history.filter(e => [e.sample_id, e.attack_method, e.defense_method, e.timestamp, e.id]
    .join(' ').toLowerCase().includes(query.trim().toLowerCase()));
  return <main className="workspace">
    <div className="heading"><h1>历史记录</h1><span>{rows.length} 次实验</span>
      <input className="search" placeholder="搜索编号、时间或方法" value={query} onChange={e => setQuery(e.target.value)} />
    </div>
    <div className="sheet archive"><table>
      <thead><tr>{['运行时间','起始样本','数量','攻击方法','防御方法','首样本判定',''].map(h => <th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.map(e => <tr key={e.id} onClick={() => handleSelect(e.id)}>
        <td>{formatDisplayTime(e.id, e.timestamp).replace('T',' ').slice(0,19)}</td>
        <td>{e.sample_id}{e.mode==='simulation' && ' · 模拟'}</td>
        <td>{e.official_kitti_metric?.samples.length ?? 1}</td>
        <td>{e.attack_method}</td><td>{e.defense_method}</td>
        <td>攻击{e.attack_success?'成功':'失败'} · 防御{e.defense_success?'成功':'失败'}</td>
        <td><button>详情 →</button></td>
      </tr>)}</tbody>
    </table>{!rows.length && <p className="p-8 text-center">{loading?'正在读取记录…':'没有匹配的实验'}</p>}</div>
    <DetailModal result={selectedResult} onClose={handleCloseModal} />
  </main>;
}
