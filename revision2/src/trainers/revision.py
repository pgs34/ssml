"""R2 routing, separately normalized losses, and realized routing statistics."""

import torch
import torch.nn.functional as F


def routing(task, out1, out2, target, margin=.005):
    with torch.no_grad():
        if task == "operator":
            r1, r2 = out1 - target, out2 - target
            different = r1.sign() != r2.sign()
            im1 = different & (r1.abs() > r2.abs())
            im2 = different & (r2.abs() > r1.abs())
            sup = ~different
            extra = {"opposite_equal": different & (r1.abs() == r2.abs()),
                     "zero1": r1 == 0, "zero2": r2 == 0}
        elif task == "classification":
            correct1, correct2 = out1.argmax(1) == target, out2.argmax(1) == target
            im1, im2 = ~correct1 & correct2, correct1 & ~correct2
            sup = ~(im1 | im2)
            extra = {}
        else:
            err1 = (out1 - target).abs().mean(1)
            err2 = (out2 - target).abs().mean(1)
            im1, im2 = err2 < err1 - margin, err1 < err2 - margin
            sup = ~(im1 | im2)
            extra = {}
        return im1, im2, sup, extra


def supervised(out, target, task):
    return F.cross_entropy(out, target) if task == "classification" else F.mse_loss(out, target)


def imitation(out, peer, task):
    if task == "classification":
        return F.kl_div(F.log_softmax(out / 2., 1), F.softmax(peer.detach() / 2., 1), reduction="batchmean") * 4.
    return F.mse_loss(out, peer.detach())


def routed_losses(task, method, outputs, target, margin=.005):
    im1, im2, sup, extra = routing(task, *outputs, target, margin)
    losses = []
    for index, local in enumerate((im1, im2)):
        own, peer = outputs[index], outputs[1-index]
        mask, sup_mask = local, sup
        if task == "forecast":
            mask = mask.unsqueeze(1).expand_as(own)
            sup_mask = sup.unsqueeze(1).expand_as(own)
        value = own.sum() * 0.
        if mask.any():
            if method == "masked-supervised":
                value = value + supervised(own[mask], target[mask], task)
            else:
                value = value + (.5 if task == "forecast" else 1.) * imitation(own[mask], peer[mask], task)
        if sup_mask.any():
            value = value + supervised(own[sup_mask], target[sup_mask], task)
        losses.append(value)
    return losses, (im1, im2, sup, extra)


class RoutingStats:
    def __init__(self, device):
        self.values = torch.zeros(16, dtype=torch.float64, device=device)

    def update(self, masks, outputs, target, task):
        im1, im2, sup, extra = masks
        with torch.no_grad():
            fields = [im1.new_tensor(im1.numel(), dtype=torch.float64), im1.sum(), im2.sum(), sup.sum(),
                      (~im1 & ~sup).sum(), (~im2 & ~sup).sum(),
                      extra.get("opposite_equal", im1.new_zeros(())).sum(),
                      extra.get("zero1", im1.new_zeros(())).sum(), extra.get("zero2", im1.new_zeros(())).sum()]
            self.values[:9] += torch.stack([x.to(torch.float64) for x in fields])
            self.values[9] += 1
            self.values[10] += im1.any()
            self.values[11] += im2.any()
            self.values[12] += sup.any()
            if task == "operator":
                for index, mask in enumerate((im1, im2)):
                    r = (outputs[index] - target).detach()
                    rp = (outputs[1-index] - target).detach()
                    weights = 1 + rp[mask].abs() / r[mask].abs()
                    self.values[13+index] += weights.sum(dtype=torch.float64)
                    if weights.numel():
                        self.values[15] = torch.maximum(self.values[15], weights.max().to(torch.float64))

    def result(self):
        v = self.values.cpu().tolist()
        names = ["units", "imitate1_count", "imitate2_count", "supervised_count", "inactive1_count",
                 "inactive2_count", "opposite_equal_count", "zero1_count", "zero2_count", "batches",
                 "imitation1_batches", "imitation2_batches", "supervised_batches", "weight1_sum", "weight2_sum", "weight_max"]
        result = dict(zip(names, v))
        for name in names[1:9]:
            result[name.replace("_count", "_fraction")] = result[name] / v[0] if v[0] else 0.
        result["weight1_mean"] = v[13] / v[1] if v[1] else None
        result["weight2_mean"] = v[14] / v[2] if v[2] else None
        return result
