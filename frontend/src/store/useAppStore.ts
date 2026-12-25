import { create } from 'zustand';
import type { ExperimentResult } from '@/api/experiment';

// 统一复用 API 层的类型，避免两处定义漂移（曾出现 mode/warnings 字段漏加）
export type { ExperimentResult };

export interface AttackParams {
  epsilon: number;
  epsilon_image: number;
  perturb_ratio: number;
  steps: number;
  step_size: number;
}

export interface DefenseParams {
  k: number;
  std_ratio: number;
  kernel_size: number;
  sigma: number;
}

export interface SamplePreview {
  sample_id: string;
  image_path: string;
  bev_path: string;
  labels: string[];
  point_count: number;
}

interface AppState {
  batchSize: number;
  setBatchSize: (size: number) => void;
  // 当前选择的样本
  currentSample: string;
  samplePreview: SamplePreview | null;
  
  // 攻击配置
  attackMethod: 'PGD';
  attackParams: AttackParams;
  
  // 防御配置
  defenseMethod: 'SOR';
  defenseParams: DefenseParams;
  
  // 实验状态
  experimentRunning: boolean;
  experimentProgress: number;
  experimentResult: ExperimentResult | null;
  
  // 历史实验
  history: ExperimentResult[];
  
  // 操作方法
  setCurrentSample: (sample: string) => void;
  setSamplePreview: (preview: SamplePreview | null) => void;
  setAttackParams: (params: AttackParams) => void;
  setDefenseParams: (params: DefenseParams) => void;
  setExperimentRunning: (running: boolean) => void;
  setExperimentProgress: (progress: number) => void;
  setExperimentResult: (result: ExperimentResult | null) => void;
  setHistory: (history: ExperimentResult[]) => void;
  addToHistory: (result: ExperimentResult) => void;
}

export const useAppStore = create<AppState>((set) => ({
  batchSize: 1,
  setBatchSize: batchSize => set({ batchSize }),
  // 初始状态
  currentSample: '000000',
  samplePreview: null,
  
  attackMethod: 'PGD',
  attackParams: {
    epsilon: 0.3,
    epsilon_image: 0.05,
    perturb_ratio: 0.22,
    steps: 10,
    step_size: 0.01,
  },
  
  defenseMethod: 'SOR',
  defenseParams: {
    k: 20,
    std_ratio: 1.0,
    kernel_size: 5,
    sigma: 1.0,
  },
  
  experimentRunning: false,
  experimentProgress: 0,
  experimentResult: null,
  
  history: [],
  
  // 操作方法
  setCurrentSample: (sample) => set({ currentSample: sample }),
  setSamplePreview: (preview) => set({ samplePreview: preview }),
  setAttackParams: (params) => set({ attackParams: params }),
  setDefenseParams: (params) => set({ defenseParams: params }),
  setExperimentRunning: (running) => set({ experimentRunning: running }),
  setExperimentProgress: (progress) => set({ experimentProgress: progress }),
  setExperimentResult: (result) => set({ experimentResult: result }),
  setHistory: (history) => set({ history }),
  addToHistory: (result) => set((state) => ({ history: [result, ...state.history] })),
}));