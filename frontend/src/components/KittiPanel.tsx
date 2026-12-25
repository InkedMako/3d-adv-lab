import { useState } from 'react';
import type { ExperimentResult } from '@/api/experiment';

const stages = [
  ['clean', '原始'], ['adversarial', '攻击后'], ['baseline', '旧防御'], ['defended', '新防御'],
];

export function KittiPanel({ result }: { result: ExperimentResult }) {
  const [kind, setKind] = useState('3D');
  const [level, setLevel] = useState('moderate');
  const [method, setMethod] = useState('AP40');
  const ap = result.official_kitti_metric;
  const avg = result.aggregate;
  if (!ap || !avg) return null;
  const select = (name: string, value: string, options: string[], set: (s: string) => void) => (
    <select aria-label={name} className="rounded border border-stone-200 bg-stone-100 p-2"
      value={value} onChange={e => set(e.target.value)}>
      {options.map(v => <option key={v}>{v}</option>)}
    </select>
  );
  const classes = Object.keys(ap.valid_gt);
  return (
    <section className="rounded-lg border border-stone-200 bg-white p-5 text-sm">
      <div className="flex flex-wrap items-center gap-3">
        <h3 className="mr-auto text-lg font-semibold">KITTI 检测精度 · {ap.samples.length} 个样本</h3>
        {select('类型', kind, ['3D', 'BEV', '2D'], setKind)}
        {select('难度', level, ['easy', 'moderate', 'hard'], setLevel)}
        {select('插值方式', method, ['AP40', 'AP11'], setMethod)}
      </div>
      <p className="my-3 text-stone-600">严格 IoU 阈值 · 汽车 0.7，行人和骑行者 0.5 · 单位 %</p>
      <div className="overflow-x-auto">
        <table className="w-full whitespace-nowrap text-right">
          <thead className="text-stone-600"><tr><th className="text-left">阶段</th>
            {classes.map(c => <th key={c}>{c} ({ap.valid_gt[c][level]})</th>)}<th>mAP</th>
          </tr></thead>
          <tbody>{stages.map(([stage, title]) => (
            <tr key={stage} className="border-t border-white/10">
              <td className="py-3 text-left">{title}</td>
              {[...classes, 'Overall'].map(c => {
                const key = 'KITTI/' + [c, kind, method, level].join('_') + (c === 'Overall' ? '' : '_strict');
                return <td key={c} className="px-2 tabular-nums">{ap.stages[stage][key]?.toFixed(2) ?? '—'}</td>;
              })}
            </tr>
          ))}</tbody>
        </table>
      </div>
      {ap.low_support && <p className="my-3 text-amber-800">括号内为有效标注数。部分组不足 41 个，AP40 可能偏低或为零。缺失类别按评估器的零分计入均值。</p>}
      <p>旧防御 → 新防御 · 平均置信度 {avg.baseline_conf_mean.toFixed(3)} → {avg.def_conf_mean.toFixed(3)}
        {' · '}防御成功率 {(100 * avg.baseline_success_rate).toFixed(1)}% → {(100 * avg.defense_success_rate).toFixed(1)}%</p>
      <p className="mt-2 text-stone-600">下方置信度与图片对应首个样本 {result.sample_id}。</p>
    </section>
  );
}
