import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, ChevronLeft, ChevronRight, Maximize2, RotateCcw, X } from 'lucide-react';
import { useAppStore } from '@/store/useAppStore';
import { getSamples, getSamplePreview } from '@/api/experiment';

function Range({title, value, min, max, step, change, unit = ''}: {
  title: string; value: number; min: number; max: number; step: number;
  change: (v: number) => void; unit?: string;
}) {
  return <label className="setting">
    <span>{title}</span><output>{unit === '%' ? Math.round(value * 100) : value}{unit}</output>
    <input type="range" min={min} max={max} step={step} value={value}
      style={{background: 'linear-gradient(to right, #394440 ' + (value-min)/(max-min)*100 + '%, #e3e5e1 0)'}}
      onChange={e => change(Number(e.target.value))} />
  </label>;
}

export function ConfigPage() {
  const { currentSample: id, setCurrentSample, batchSize, setBatchSize, samplePreview: preview,
    setSamplePreview, attackParams: a, defenseParams: d, setAttackParams, setDefenseParams } = useAppStore();
  const [samples, setSamples] = useState<string[]>([]);
  const [error, setError] = useState('');
  const [zoom, setZoom] = useState('');
  const index = samples.indexOf(id);
  function select(next: string) {
    setCurrentSample(next);
    if (samples.length - samples.indexOf(next) < batchSize) setBatchSize(1);
  }
  useEffect(() => {
    getSamples().then(list => {
      setSamples(list);
      if (!list.length) setError('没有可用样本');
      else if (!list.includes(useAppStore.getState().currentSample)) setCurrentSample(list[0]);
    }).catch(() => setError('无法读取样本列表，请检查后端连接'));
  }, [setCurrentSample]);
  useEffect(() => {
    if (index < 0) return;
    let live = true;
    setError('');
    setSamplePreview(null);
    getSamplePreview(id).then(item => { if (live) setSamplePreview(item); })
      .catch(() => { if (live) setError('样本预览加载失败'); });
    return () => { live = false; };
  }, [id, index, setSamplePreview]);
  const image = (path: string | undefined, title: string) => path ?
    <button className="frame" onClick={() => setZoom('/files/' + path)} aria-label={'放大' + title}>
      <img src={'/files/' + path} alt={title}/><Maximize2 size={16}/>
    </button> : <div className="loading">{error || '读取样本中…'}</div>;
  const labels = (preview?.labels || []).filter(name => name !== 'DontCare');
  return <main className="workspace">
    <div className="heading"><h1>实验配置</h1><span>KITTI / training</span>
      <Link className="primary" to="/experiment">确认配置 <ArrowRight size={16}/></Link>
    </div>
    <div className="desk">
      <section className="sheet samples">
        <div className="toolbar">
          <label>样本<select value={id} onChange={e => select(e.target.value)}>
            {samples.map(s => <option key={s}>{s}</option>)}</select></label>
          <div className="stepper"><button aria-label="上一样本" disabled={index <= 0} onClick={() => select(samples[index-1])}><ChevronLeft size={16}/></button>
            <button aria-label="下一样本" disabled={index < 0 || index >= samples.length-1} onClick={() => select(samples[index+1])}><ChevronRight size={16}/></button></div>
          <label className="batch">评估数量<select value={batchSize} onChange={e => setBatchSize(Number(e.target.value))}>
            {[1,10,50,100,200].map(n => <option key={n} value={n} disabled={samples.length-index<n}>{n} 个</option>)}</select></label>
        </div>
        <figure><figcaption>前视相机 <small>CAM 02</small></figcaption>{image(preview?.image_path,'前视图像')}</figure>
        <div className="lower">
          <figure><figcaption>点云俯视图 <small>BEV</small></figcaption>{image(preview?.bev_path,'点云俯视图')}</figure>
          <div className="metadata"><h2>样本信息</h2>
            <dl><dt>样本编号</dt><dd>{id}</dd><dt>点云数量</dt><dd>{preview?.point_count.toLocaleString() ?? '—'}</dd>
            <dt>标注目标</dt><dd>{preview ? labels.length : '—'}</dd></dl>
            {[...new Set(labels)].map(name => <div className="object" key={name}>{name}<span>× {labels.filter(n => n === name).length}</span></div>)}
            {batchSize > 1 && <p>从 {id} 到 {samples[index+batchSize-1]}，仅预览首个样本。</p>}
          </div>
        </div>
      </section>
      <aside className="sheet settings">
        <div className="toolbar"><h2>实验参数</h2><button onClick={() => {
          const defaults = useAppStore.getInitialState();
          setAttackParams(defaults.attackParams); setDefenseParams(defaults.defenseParams);
        }}><RotateCcw size={14}/>恢复默认</button></div>
        <fieldset><legend>点云扰动 <small>随机符号</small></legend>
          <Range title="扰动幅度" value={a.epsilon} min={0.01} max={0.5} step={0.01} unit=" m" change={epsilon => setAttackParams({...a, epsilon})}/>
          <Range title="扰动比例" value={a.perturb_ratio} min={0.05} max={0.5} step={0.01} unit="%" change={perturb_ratio => setAttackParams({...a, perturb_ratio})}/>
        </fieldset>
        <fieldset><legend>图像攻击 <small>ART PGD · 归一化</small></legend>
          <Range title="扰动上限" value={a.epsilon_image} min={0.001} max={0.2} step={0.001} change={epsilon_image => setAttackParams({...a, epsilon_image})}/>
          <Range title="迭代次数" value={a.steps} min={1} max={50} step={1} change={steps => setAttackParams({...a, steps})}/>
          <Range title="步长" value={a.step_size} min={0.001} max={0.1} step={0.001} change={step_size => setAttackParams({...a, step_size})}/>
        </fieldset>
        <fieldset><legend>防御处理 <small>扫描线修复与自适应滤波</small></legend>
          <Range title="近邻数" value={d.k} min={5} max={50} step={1} change={k => setDefenseParams({...d, k})}/>
          <Range title="标准差阈值" value={d.std_ratio} min={0.5} max={3} step={0.1} change={std_ratio => setDefenseParams({...d, std_ratio})}/>
          <Range title="高斯核大小" value={d.kernel_size} min={3} max={15} step={2} change={kernel_size => setDefenseParams({...d, kernel_size})}/>
          <Range title="高斯标准差" value={d.sigma} min={0.5} max={5} step={0.1} change={sigma => setDefenseParams({...d, sigma})}/>
        </fieldset>
        <p>同时计算原 SOR 防御基线。建议批量评估 AP40。</p>
      </aside>
    </div>
    {zoom && <button autoFocus aria-label="关闭预览" className="zoom" onClick={() => setZoom('')} onKeyDown={e => {if(e.key==='Escape') setZoom('')}}><X/><img src={zoom} alt="放大预览"/></button>}
  </main>;
}
