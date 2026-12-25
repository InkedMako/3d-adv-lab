import { KittiPanel } from '@/components/KittiPanel';
import { useEffect, useState } from 'react';

import { useAppStore } from '@/store/useAppStore';
import { runExperiment, getExperimentProgress, getExperimentResult } from '@/api/experiment';
import { Play, Pause, Image, Layers, BarChart3, CheckCircle, XCircle, Loader2, Boxes } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

export function ExperimentPage() {

  const {
    currentSample, batchSize,
    attackMethod,
    attackParams,
    defenseMethod,
    defenseParams,
    experimentRunning,
    experimentProgress,
    experimentResult,
    setExperimentRunning,
    setExperimentProgress,
    setExperimentResult,
    addToHistory,
  } = useAppStore();

  const [experimentId, setExperimentId] = useState<string | null>(null);
  const [status, setStatus] = useState<'idle' | 'pending' | 'running' | 'completed' | 'failed'>('idle');

  const [message, setMessage] = useState('');

  const handleRun = async () => {
    setMessage('正在提交实验');
    setStatus('running');
    setExperimentRunning(true);
    setExperimentProgress(0);
    setExperimentResult(null);

    try {
      // 运行实验
      const result = await runExperiment({
        sample_id: currentSample,
        batch_size: batchSize,
        attack_method: attackMethod,
        attack_params: attackParams,
        defense_method: defenseMethod,
        defense_params: defenseParams,
      });
      setExperimentId(result.experiment_id);

      // 监控进度
      const pollProgress = async () => {
        try {
          const progress = await getExperimentProgress(result.experiment_id);
          setExperimentProgress(progress.progress);
          setStatus(progress.status);
          setMessage(progress.message);

          // 后端启动线程后先写 pending，再切 running，两者都要继续轮询
          if (progress.status === 'pending' || progress.status === 'running') {
            setTimeout(pollProgress, 1000);
          } else if (progress.status === 'completed') {
            // 获取结果
            const expResult = await getExperimentResult(result.experiment_id);
            setExperimentResult(expResult);
            addToHistory(expResult);
            setExperimentRunning(false);
          } else {
            const message = (progress as { message?: string }).message || '实验失败';
            console.error('实验失败:', message);
            setStatus('failed');
            setExperimentRunning(false);
          }
        } catch (error) {
          console.error('进度查询错误:', error);
          setTimeout(pollProgress, 2000);
        }
      };
      pollProgress();
    } catch (error) {
      setMessage(String(error));
      console.error(error);
      setStatus('failed');
      setExperimentRunning(false);
    }
  };

  // 准备置信度图表数据
  const chartData = experimentResult?.predictions ? [
    { name: '原始', value: experimentResult.predictions.original?.confidence || 0, color: '#435766' },
    { name: '攻击后', value: experimentResult.predictions.attacked?.confidence || 0, color: '#d14b2b' },
    { name: '防御后', value: experimentResult.predictions.defended?.confidence || 0, color: '#357861' },
  ] : [];

  return (
    <div className="run-page">
      {/* 顶部导航 */}
      

      <div className="workspace">
        <div className="heading"><h1>实验运行</h1><span>KITTI / MVXNet</span></div>
        <div className="bg-white rounded-lg p-6 border border-stone-200 mb-8">
          <div className="flex flex-wrap gap-4 items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold mb-2">{experimentRunning ? '正在运行' : status === 'failed' ? '运行失败' : experimentResult ? '已完成' : '等待启动'}</h2>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
                <span className="text-stone-600">样本: <span className="text-stone-800">{currentSample} 起 · {batchSize} 个</span></span>
                <span className="text-stone-600">攻击: <span className="text-stone-800">ART PGD + 点云随机符号扰动</span></span>
                <span className="text-stone-600">防御: <span className="text-stone-800">扫描线修复 + 自适应滤波 + 高斯模糊</span></span>
              </div>
            </div>
            <button
              onClick={handleRun}
              disabled={experimentRunning}
              className="primary font-semibold rounded-lg px-6 py-3 flex items-center gap-2 transition-all"
            >
              {experimentRunning ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  运行中...
                </>
              ) : (
                <>
                  <Play className="w-5 h-5" />
                  开始实验
                </>
              )}
            </button>
          </div>

          {/* 进度条 */}
          {status !== 'idle' && (
            <div className="mt-6">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm text-stone-600">{status === 'failed' ? '实验失败 · ' : ''}{message}</span>
                <span className="text-sm text-stone-800">{experimentProgress}%</span>
              </div>
              <div className="h-2 bg-stone-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-orange-700 transition-all duration-500"
                  style={{ width: `${experimentProgress}%` }}
                />
              </div>
            </div>
          )}
        </div>

        {status === 'completed' && experimentId && (
          <a className="text-stone-800" href={`/outputs/${experimentId}/report.json`} target="_blank" rel="noreferrer">
            查看 ART 原始报告
          </a>
        )}

        {!experimentResult && <section className="sheet summary">
          <h2>本次配置</h2>
          <dl>{[['点云扰动', attackParams.epsilon+' m · '+Math.round(attackParams.perturb_ratio*100)+'%'],
          ['图像 PGD', attackParams.steps+' 步 · 步长 '+attackParams.step_size+' · 上限 '+attackParams.epsilon_image],
          ['点云滤波','近邻 '+defenseParams.k+' · 阈值 '+defenseParams.std_ratio],
          ['高斯滤波','核大小 '+defenseParams.kernel_size+' · σ '+defenseParams.sigma]].map(([label,value]) =>
            <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
        </section>}
        {/* 3D 观察器入口：把当前样本的点云 + 检测框放到可拖动视角的三维场景里 */}
        <div className="mb-4 flex justify-end">
          <a
            href={`/viewer3d/?sample=${currentSample}&stage=clean`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-2 rounded-lg border border-stone-300 bg-white px-3 py-1.5 text-sm text-orange-800 transition hover:bg-stone-100"
          >
            <Boxes className="h-4 w-4" />
            查看预生成的 3D 示例
          </a>
        </div>

        {/* 模拟结果警告：真实推理不可用时后端会显式标记 mode=simulation */}
        {experimentResult?.mode === 'simulation' && (
          <div className="mb-8 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-800">
            本次结果由模拟器生成（真实模型推理不可用），仅用于界面演示，不可用于实验结论。
            {experimentResult.warnings?.length ? ` 原因：${experimentResult.warnings[0]}` : ''}
          </div>
        )}

        {/* 结果展示 */}
        {experimentResult && (
          <div className="space-y-8">
            <KittiPanel result={experimentResult} />
            {/* 识别结果 */}
            <div className="bg-white rounded-lg p-6 border border-stone-200">
              <div className="flex items-center gap-2 mb-6">
                <BarChart3 className="w-5 h-5 text-stone-800" />
                <h2 className="text-lg font-semibold">识别结果</h2>
              </div>

              <div className="grid md:grid-cols-3 gap-4 mb-6">
                <div className="bg-stone-100 rounded-lg p-4 text-center">
                  <div className="text-2xl font-bold text-stone-800">{experimentResult.predictions.original?.class || '-'}</div>
                  <div className="text-lg">{((experimentResult.predictions.original?.confidence || 0) * 100).toFixed(1)}%</div>
                  <div className="text-sm text-stone-600 mt-1">原始预测</div>
                </div>
                <div className="bg-stone-100 rounded-lg p-4 text-center">
                  <div className="text-2xl font-bold text-red-700">{experimentResult.predictions.attacked?.class || '-'}</div>
                  <div className="text-lg">{((experimentResult.predictions.attacked?.confidence || 0) * 100).toFixed(1)}%</div>
                  <div className="text-sm text-stone-600 mt-1">攻击后预测</div>
                </div>
                <div className="bg-stone-100 rounded-lg p-4 text-center">
                  <div className="text-2xl font-bold text-emerald-700">{experimentResult.predictions.defended?.class || '-'}</div>
                  <div className="text-lg">{((experimentResult.predictions.defended?.confidence || 0) * 100).toFixed(1)}%</div>
                  <div className="text-sm text-stone-600 mt-1">防御后预测</div>
                </div>
              </div>

              {/* 置信度图表 */}
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e4e1" />
                  <XAxis dataKey="name" stroke="#888" />
                  <YAxis domain={[0, 1]} stroke="#888" />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#fff', border: '1px solid #435766' }}
                    formatter={(value: number) => `${(value * 100).toFixed(1)}%`}
                  />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                    {chartData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>

              {/* 成功状态 */}
              <div className="flex items-center justify-center gap-8 mt-6">
                <div className="flex items-center gap-2">
                  {experimentResult.attack_success ? (
                    <CheckCircle className="w-5 h-5 text-emerald-700" />
                  ) : (
                    <XCircle className="w-5 h-5 text-red-700" />
                  )}
                  <span>攻击: {experimentResult.attack_success ? '成功' : '失败'}</span>
                </div>
                <div className="flex items-center gap-2">
                  {experimentResult.defense_success ? (
                    <CheckCircle className="w-5 h-5 text-emerald-700" />
                  ) : (
                    <XCircle className="w-5 h-5 text-red-700" />
                  )}
                  <span>防御: {experimentResult.defense_success ? '成功' : '失败'}</span>
                </div>
              </div>
            </div>

            {/* 图像对比 */}
            <div className="bg-white rounded-lg p-6 border border-stone-200">
              <div className="flex items-center gap-2 mb-6">
                <Image className="w-5 h-5 text-stone-800" />
                <h2 className="text-lg font-semibold">图像对比</h2>
              </div>
              <div className="grid md:grid-cols-3 gap-4">
                <div>
                  <div className="text-sm text-stone-600 mb-2 text-center">原始图像</div>
                  <img
                    src={`/files/${experimentResult.images.original}`}
                    alt="原始图像"
                    className="w-full rounded-lg border border-stone-200"
                  />
                </div>
                <div>
                  <div className="text-sm text-stone-600 mb-2 text-center">攻击后图像</div>
                  <img
                    src={`/files/${experimentResult.images.attacked}`}
                    alt="攻击后图像"
                    className="w-full rounded-lg border border-stone-200"
                  />
                </div>
                <div>
                  <div className="text-sm text-stone-600 mb-2 text-center">防御后图像</div>
                  <img
                    src={`/files/${experimentResult.images.defended}`}
                    alt="防御后图像"
                    className="w-full rounded-lg border border-stone-200"
                  />
                </div>
              </div>
            </div>

            {/* BEV对比 */}
            <div className="bg-white rounded-lg p-6 border border-stone-200">
              <div className="flex items-center gap-2 mb-6">
                <Layers className="w-5 h-5 text-stone-800" />
                <h2 className="text-lg font-semibold">点云BEV对比</h2>
              </div>
              <div className="grid md:grid-cols-3 gap-4">
                <div>
                  <div className="text-sm text-stone-600 mb-2 text-center">原始BEV</div>
                  <img
                    src={`/files/${experimentResult.bevs.original}`}
                    alt="原始BEV"
                    className="w-full rounded-lg border border-stone-200"
                  />
                </div>
                <div>
                  <div className="text-sm text-stone-600 mb-2 text-center">攻击后BEV</div>
                  <img
                    src={`/files/${experimentResult.bevs.attacked}`}
                    alt="攻击后BEV"
                    className="w-full rounded-lg border border-stone-200"
                  />
                </div>
                <div>
                  <div className="text-sm text-stone-600 mb-2 text-center">防御后BEV</div>
                  <img
                    src={`/files/${experimentResult.bevs.defended}`}
                    alt="防御后BEV"
                    className="w-full rounded-lg border border-stone-200"
                  />
                </div>
              </div>
            </div>

            {/* 三阶段点云投影 */}
            <div className="bg-white rounded-lg p-6 border border-stone-200">
              <h2 className="text-lg font-semibold mb-6">三阶段点云投影</h2>
              <img
                src={`/files/${experimentResult.images.comparison}`}
                alt="三阶段点云投影"
                className="w-full rounded-lg border border-stone-200"
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}