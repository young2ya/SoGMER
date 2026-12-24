"""Training loop for SoGMER."""

import math
import time
from copy import deepcopy
import torch.nn.functional as F

from utils import *


def Proposed_train(args, train_loader, unlabeled_loader, test_loader, model, optimizer, scheduler, ema_model, patience):
    """Train SoGMER with cross-entropy, entropy, and soft triplet losses."""
    test_accs = []
    end = time.time()
    best_loss = float('inf')

    if args.world_size > 1:
        labeled_epoch = 0
        unlabeled_epoch = 0
        train_loader.sampler.set_epoch(labeled_epoch)
        unlabeled_loader.sampler.set_epoch(unlabeled_epoch)

    labeled_iter = iter(train_loader)
    unlabeled_iter = iter(unlabeled_loader)

    model.train()
    for epoch in range(args.epochs):
        batch_time = AverageMeter()
        losses = AverageMeter()

        if not args.no_progress:
            p_bar = tqdm(range(args.train_iteration), disable=args.local_rank not in [-1, 0])

        for batch_idx in range(args.train_iteration):
            try:
                aug_list, target_x = next(labeled_iter)
            except:
                if args.world_size > 1:
                    labeled_epoch += 1
                    train_loader.sampler.set_epoch(labeled_epoch)
                labeled_iter = iter(train_loader)

                aug_list, target_x = next(labeled_iter)

            target_x = target_x.long()

            try:
                unaug_list, _ = next(unlabeled_iter)
            except:
                if args.world_size > 1:
                    unlabeled_epoch += 1
                    unlabeled_loader.sampler.set_epoch(unlabeled_epoch)
                unlabeled_iter = iter(unlabeled_loader)
                unaug_list, _ = next(unlabeled_iter)

                
            inputs_x = torch.cat(aug_list, dim=0).to(args.device)
            targets_x = torch.cat([target_x for _ in range(len(aug_list))], dim=0).to(args.device)

            inputs_u = torch.cat(unaug_list, dim=0).to(args.device)

            if not getattr(args, 'no_mixup', False):
                inputs_x, targets_x = mixup_data_within_cls(inputs_x, targets_x)

            logits_x, probs_x = model(inputs_x)
            logits_u, probs_u = model(inputs_u)
            probs_u = F.softmax(probs_u, dim=1)

            with torch.no_grad():
                p_max, p_label = probs_u.max(dim=1)
                mask = p_max.ge(args.threshold)

                p_hard = F.one_hot(p_label, num_classes=args.num_classes).float()

                probs_u = torch.where(mask.unsqueeze(1), p_hard, probs_u)

            labeled_loss = F.cross_entropy(probs_x, targets_x, reduction='mean')
            loss = labeled_loss

            if not getattr(args, 'no_entropy', False):
                entropy_u = calculate_entropy(probs_u).mean()
                loss = loss + args.reg_weight * entropy_u

            if not getattr(args, 'no_triplet', False):
                triplet_loss = batch_triplet_loss(args, logits_x, targets_x, logits_u, probs_u)
                loss = loss + args.reg_weight * triplet_loss

            losses.update(loss.item())
            loss.backward()
            optimizer.step()
            scheduler.step()
            if args.use_ema:
                ema_model.update(model)
            model.zero_grad()
            optimizer.zero_grad()

            batch_time.update(time.time() - end)
            end = time.time()
            if not args.no_progress:
                p_bar.set_description(
                    "Train Epoch: {epoch}/{epochs:4}. Iter: {batch:4}/{iter:4}. Ir: {lr:.4f}. Batch: {bt:.3f}s. Loss: {loss:.4f}.".format(
                        epoch=epoch + 1,
                        epochs=args.epochs,
                        batch=batch_idx + 1,
                        iter=args.train_iteration,
                        lr=scheduler.get_last_lr()[0],
                        bt=batch_time.avg,
                        loss=losses.avg))
                p_bar.update()

        if not args.no_progress:
            p_bar.close()

        if args.use_ema:
            test_model = ema_model.ema
        else:
            test_model = model

        if args.local_rank in [-1, 0]:
            test_loss, test_acc, test_f1 = test(args, test_loader, test_model)

            test_accs.append(test_acc)

            if math.isnan(test_loss) or test_loss >= best_loss:
                patience += 1
                if patience >= args.patience_limit:
                    break
            else:
                best_loss = deepcopy(test_loss)
                patience = 0
                torch.save(model.state_dict(), f'./result/{run_id(args)}.pth')
            print(f"patience : {patience + 1}/{args.patience_limit}")
