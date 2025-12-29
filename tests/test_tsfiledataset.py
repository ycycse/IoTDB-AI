from iotdb_ai.tsfile.dataset import TsFileDataset

dataset = TsFileDataset(tsfile_paths="/Users/ycycse/WorkSpace/IoTDB-AI/tests/timebench.tsfile", seq_len=96, pred_len=24, window_stride=1)