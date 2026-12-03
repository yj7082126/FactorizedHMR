import math
from typing import List

import numpy as np
import torch
from scipy.ndimage.filters import gaussian_filter

from . import util
from .model import bodypose_model, bodypose_25_model


class Body(object):
    def __init__(self, model_path):
        if model_path.endswith("_25.pth"):
            self.model = bodypose_25_model()
            model_dict = torch.load(model_path, map_location="cpu")
            self.njoint = 26
            self.npaf = 52
            self.output_order = "heatmap_paf"
        else:
            self.model = bodypose_model()
            model_dict = util.transfer(self.model, torch.load(model_path, map_location="cpu"))
            self.njoint = 19
            self.npaf = 38
            self.output_order = "paf_heatmap"
        self.model.load_state_dict(model_dict)
        self.model.eval()

    def to(self, device):
        self.model.to(device)
        return self

    def _run_network(self, oriImgs):
        device = next(iter(self.model.parameters())).device
        scale_search = [0.5]
        boxsize = 368
        stride = 8
        padValue = 128

        if isinstance(oriImgs, np.ndarray):
            if oriImgs.ndim == 3:
                oriImgs = [oriImgs]
            elif oriImgs.ndim == 4:
                oriImgs = [frame for frame in oriImgs]
            else:
                raise ValueError(f"Expected image array with 3 or 4 dims, got shape {oriImgs.shape}")
        else:
            oriImgs = list(oriImgs)

        if len(oriImgs) == 0:
            return []

        img_h, img_w = oriImgs[0].shape[:2]
        if any(img.shape[:2] != (img_h, img_w) for img in oriImgs):
            raise ValueError("Batched OpenPose inference requires all frames in a batch to have identical spatial size.")

        multiplier = [x * boxsize / img_h for x in scale_search]
        outputs = [(np.zeros((img_h, img_w, self.njoint)), np.zeros((img_h, img_w, self.npaf))) for _ in oriImgs]

        for scale in multiplier:
            batch = []
            pads = []
            padded_shapes = []
            for oriImg in oriImgs:
                imageToTest = util.smart_resize_k(oriImg, fx=scale, fy=scale)
                imageToTest_padded, pad = util.padRightDownCorner(imageToTest, stride, padValue)
                im = np.transpose(np.float32(imageToTest_padded), (2, 0, 1)) / 256 - 0.5
                batch.append(im)
                pads.append(pad)
                padded_shapes.append(imageToTest_padded.shape[:2])

            data = torch.from_numpy(np.ascontiguousarray(np.stack(batch, axis=0))).float().to(device)
            with torch.no_grad():
                out1, out2 = self.model(data)
            if self.output_order == "heatmap_paf":
                heatmaps, pafs = out1, out2
            else:
                pafs, heatmaps = out1, out2

            heatmaps = heatmaps.detach().cpu().numpy()
            pafs = pafs.detach().cpu().numpy()

            for idx, oriImg in enumerate(oriImgs):
                heatmap = np.transpose(heatmaps[idx], (1, 2, 0))
                heatmap = util.smart_resize_k(heatmap, fx=stride, fy=stride)
                padded_h, padded_w = padded_shapes[idx]
                pad = pads[idx]
                heatmap = heatmap[: padded_h - pad[2], : padded_w - pad[3], :]
                heatmap = util.smart_resize(heatmap, (img_h, img_w))

                paf = np.transpose(pafs[idx], (1, 2, 0))
                paf = util.smart_resize_k(paf, fx=stride, fy=stride)
                paf = paf[: padded_h - pad[2], : padded_w - pad[3], :]
                paf = util.smart_resize(paf, (img_h, img_w))

                outputs[idx][0][:] += heatmap / len(multiplier)
                outputs[idx][1][:] += paf / len(multiplier)

        return outputs

    def _parse_pose(self, heatmap_avg, paf_avg, image_shape):
        thre1 = 0.1
        thre2 = 0.05
        img_h = image_shape[0]

        all_peaks = []
        peak_counter = 0

        for part in range(self.njoint - 1):
            map_ori = heatmap_avg[:, :, part]
            one_heatmap = gaussian_filter(map_ori, sigma=3)

            map_left = np.zeros(one_heatmap.shape)
            map_left[1:, :] = one_heatmap[:-1, :]
            map_right = np.zeros(one_heatmap.shape)
            map_right[:-1, :] = one_heatmap[1:, :]
            map_up = np.zeros(one_heatmap.shape)
            map_up[:, 1:] = one_heatmap[:, :-1]
            map_down = np.zeros(one_heatmap.shape)
            map_down[:, :-1] = one_heatmap[:, 1:]

            peaks_binary = np.logical_and.reduce(
                (one_heatmap >= map_left, one_heatmap >= map_right, one_heatmap >= map_up, one_heatmap >= map_down, one_heatmap > thre1))
            peaks = list(zip(np.nonzero(peaks_binary)[1], np.nonzero(peaks_binary)[0]))
            peaks_with_score = [x + (map_ori[x[1], x[0]],) for x in peaks]
            peak_id = range(peak_counter, peak_counter + len(peaks))
            peaks_with_score_and_id = [peaks_with_score[i] + (peak_id[i],) for i in range(len(peak_id))]

            all_peaks.append(peaks_with_score_and_id)
            peak_counter += len(peaks)

        if self.njoint == 19:
            limbSeq = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9],
                   [9, 10], [1, 11], [11, 12], [12, 13], [1, 0], [0, 14], [14, 16],
                   [0, 15], [15, 17]]
            mapIdx = [[12, 13],[20, 21],[14, 15],[16, 17],[22, 23],[24, 25],[0, 1],[2, 3],
                           [4, 5],[6, 7],[8, 9],[10, 11],[28, 29],[30, 31],[34, 35],[32, 33],
                               [36, 37]]
        elif self.njoint == 26:
            limbSeq = [[1,0],[1,2],[2,3],[3,4],[1,5],[5,6],[6,7],[1,8],[8,9],[9,10],
                            [10,11],[8,12],[12,13],[13,14],[0,15],[0,16],[15,17],[16,18],
                                [11,24],[11,22],[14,21],[14,19],[22,23],[19,20]]
            mapIdx = [[30, 31],[14, 15],[16, 17],[18, 19],[22, 23],[24, 25],[26, 27],[0, 1],[6, 7],
                           [2, 3],[4, 5],  [8, 9],[10, 11],[12, 13],[32, 33],[34, 35],[36,37],[38,39],
                               [50,51],[46,47],[44,45],[40,41],[48,49],[42,43]]
        else:
            raise ValueError(f"Unsupported joint count: {self.njoint}")

        connection_all = []
        special_k = []
        mid_num = 10

        for k in range(len(mapIdx)):
            score_mid = paf_avg[:, :, mapIdx[k]]
            candA = all_peaks[limbSeq[k][0]]
            candB = all_peaks[limbSeq[k][1]]
            nA = len(candA)
            nB = len(candB)
            indexA, indexB = limbSeq[k]
            if (nA != 0 and nB != 0):
                connection_candidate = []
                for i in range(nA):
                    for j in range(nB):
                        vec = np.subtract(candB[j][:2], candA[i][:2])
                        norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1])
                        norm = max(0.001, norm)
                        vec = np.divide(vec, norm)

                        startend = list(zip(np.linspace(candA[i][0], candB[j][0], num=mid_num),
                                            np.linspace(candA[i][1], candB[j][1], num=mid_num)))

                        vec_x = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 0]
                                          for I in range(len(startend))])
                        vec_y = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 1]
                                          for I in range(len(startend))])

                        score_midpts = np.multiply(vec_x, vec[0]) + np.multiply(vec_y, vec[1])
                        score_with_dist_prior = sum(score_midpts) / len(score_midpts) + min(
                            0.5 * img_h / norm - 1, 0)
                        criterion1 = len(np.nonzero(score_midpts > thre2)[0]) > 0.8 * len(score_midpts)
                        criterion2 = score_with_dist_prior > 0
                        if criterion1 and criterion2:
                            connection_candidate.append(
                                [i, j, score_with_dist_prior, score_with_dist_prior + candA[i][2] + candB[j][2]])

                connection_candidate = sorted(connection_candidate, key=lambda x: x[2], reverse=True)
                connection = np.zeros((0, 5))
                for c in range(len(connection_candidate)):
                    i, j, s = connection_candidate[c][0:3]
                    if (i not in connection[:, 3] and j not in connection[:, 4]):
                        connection = np.vstack([connection, [candA[i][3], candB[j][3], s, i, j]])
                        if (len(connection) >= min(nA, nB)):
                            break

                connection_all.append(connection)
            else:
                special_k.append(k)
                connection_all.append([])

        subset = -1 * np.ones((0, self.njoint + 1))
        candidate = np.array([item for sublist in all_peaks for item in sublist])

        for k in range(len(mapIdx)):
            if k not in special_k:
                partAs = connection_all[k][:, 0]
                partBs = connection_all[k][:, 1]
                indexA, indexB = np.array(limbSeq[k])

                for i in range(len(connection_all[k])):
                    found = 0
                    subset_idx = [-1, -1]
                    for j in range(len(subset)):
                        if subset[j][indexA] == partAs[i] or subset[j][indexB] == partBs[i]:
                            subset_idx[found] = j
                            found += 1

                    if found == 1:
                        j = subset_idx[0]
                        if subset[j][indexB] != partBs[i]:
                            subset[j][indexB] = partBs[i]
                            subset[j][-1] += 1
                            subset[j][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]
                    elif found == 2:
                        j1, j2 = subset_idx
                        membership = ((subset[j1] >= 0).astype(int) + (subset[j2] >= 0).astype(int))[:-2]
                        if len(np.nonzero(membership == 2)[0]) == 0:
                            subset[j1][:-2] += (subset[j2][:-2] + 1)
                            subset[j1][-2:] += subset[j2][-2:]
                            subset[j1][-2] += connection_all[k][i][2]
                            subset = np.delete(subset, j2, 0)
                        else:
                            subset[j1][indexB] = partBs[i]
                            subset[j1][-1] += 1
                            subset[j1][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]

                    elif not found and k < self.njoint - 2:
                        row = -1 * np.ones(self.njoint + 1)
                        row[indexA] = partAs[i]
                        row[indexB] = partBs[i]
                        row[-1] = 2
                        row[-2] = sum(candidate[connection_all[k][i, :2].astype(int), 2]) + connection_all[k][i][2]
                        subset = np.vstack([subset, row])

        deleteIdx = []
        for i in range(len(subset)):
            if subset[i][-1] < 4 or subset[i][-2] / subset[i][-1] < 0.4:
                deleteIdx.append(i)
        subset = np.delete(subset, deleteIdx, axis=0)

        return self.format_body_keypoints(candidate, subset)

    def __call__(self, oriImg):
        return self.__call_batch__([oriImg])[0]

    def __call_batch__(self, oriImgs):
        outputs = self._run_network(oriImgs)
        return [self._parse_pose(heatmap_avg, paf_avg, heatmap_avg.shape) for heatmap_avg, paf_avg in outputs]

    def format_body_keypoints(self, candidate: np.ndarray, subset: np.ndarray) -> List[np.ndarray]:
        """
        Convert the OpenPose parser output into plain [J, 3] arrays.

        Each returned array contains pixel-space keypoints as [x, y, score].
        Missing joints are encoded as [nan, nan, 0].
        """
        num_joints = self.njoint - 1
        bodies = []
        for person in subset:
            keypoints = np.full((num_joints, 3), np.nan, dtype=np.float32)
            keypoints[:, 2] = 0.0
            for joint_idx, candidate_index in enumerate(person[:-2].astype(int)):
                if candidate_index == -1:
                    continue
                keypoints[joint_idx, 0] = candidate[candidate_index][0]
                keypoints[joint_idx, 1] = candidate[candidate_index][1]
                keypoints[joint_idx, 2] = candidate[candidate_index][2]
            bodies.append(keypoints)
        return bodies
