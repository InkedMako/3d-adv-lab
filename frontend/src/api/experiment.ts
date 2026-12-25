const API_BASE = '/api';

export interface SamplePreview {
  sample_id: string;
  image_path: string;
  bev_path: string;
  labels: string[];
  point_count: number;
}

export interface KittiMetric {
  samples: string[];
  valid_gt: Record<string, Record<string, number>>;
  stages: Record<string, Record<string, number>>;
  low_support: boolean;
}

export interface ExperimentResult {
  official_kitti_metric?: KittiMetric;
  aggregate?: Record<string, number>;
  id: string;
  sample_id: string;
  timestamp: string;
  /** "real" = 真实 MVXNet 推理；"simulation" = 推理不可用时的界面演示数据 */
  mode?: 'real' | 'simulation';
  warnings?: string[];
  model?: string;
  attack_method: string;
  defense_method: string;
  attack_params: {
    epsilon: number;
    perturb_ratio: number;
    steps: number;
    step_size: number;
    epsilon_image?: number;
  };
  defense_params: {
    k: number;
    std_ratio: number;
    kernel_size: number;
    sigma: number;
  };
  predictions: {
    original: { class: string; confidence: number };
    attacked: { class: string; confidence: number };
    defended: { class: string; confidence: number };
  };
  attack_success: boolean;
  defense_success: boolean;
  images: {
    original: string;
    attacked: string;
    defended: string;
    comparison: string;
  };
  bevs: {
    original: string;
    attacked: string;
    defended: string;
  };
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    throw new Error(`${url} -> HTTP ${response.status} ${text.slice(0, 200)}`);
  }
  return (await response.json()) as T;
}

// 获取样本列表
export async function getSamples(): Promise<string[]> {
  const data = await requestJson<{ samples: string[] }>(`${API_BASE}/samples`);
  return data.samples;
}

// 获取样本预览
export async function getSamplePreview(sampleId: string): Promise<SamplePreview> {
  return requestJson<SamplePreview>(`${API_BASE}/samples/${sampleId}/preview`);
}

// 运行实验
export async function runExperiment(params: {
  batch_size?: number;
  sample_id: string;
  attack_method: 'PGD';
  attack_params: {
    epsilon: number;
    perturb_ratio: number;
    steps: number;
    step_size: number;
    epsilon_image?: number;
  };
  defense_method: 'SOR';
  defense_params: {
    k: number;
    std_ratio: number;
    kernel_size: number;
    sigma: number;
  };
}): Promise<{ experiment_id: string; script_path: string; output_dir: string }> {
  return requestJson(`${API_BASE}/experiment/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}

// 获取实验进度
export async function getExperimentProgress(experimentId: string): Promise<{
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress: number;
  message: string;
}> {
  const response = await fetch(`${API_BASE}/experiment/${experimentId}/progress`);
  const text = await response.text();
  if (!text) {
    return { status: 'running', progress: 0, message: '等待启动' };
  }
  try {
    return JSON.parse(text);
  } catch {
    return { status: 'running', progress: 0, message: '等待启动' };
  }
}

// 获取实验结果
export async function getExperimentResult(experimentId: string): Promise<ExperimentResult> {
  return requestJson<ExperimentResult>(`${API_BASE}/experiment/${experimentId}/result`);
}

// 获取历史实验列表
export async function getHistory(): Promise<ExperimentResult[]> {
  const data = await requestJson<{ experiments: ExperimentResult[] }>(`${API_BASE}/history`);
  return data.experiments;
}

// 获取历史实验详情
export async function getHistoryDetail(experimentId: string): Promise<ExperimentResult> {
  return requestJson<ExperimentResult>(`${API_BASE}/history/${experimentId}`);
}
