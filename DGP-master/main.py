import os
import copy
import yaml
import argparse
import pandas as pd
from gc import collect

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
# from geojson import coords
from tqdm import tqdm
from pathlib import Path

from dataset_modules.dataset_generic import Generic_MIL_Dataset, Generic_Split
# from torch.utils.tensorboard import SummaryWriter
import logging
from utils.general import AverageMeter, CSVWriter, EarlyStop, increment_path, BestVariable, init_seeds, \
    save_checkpoint
from utils.losses import define_loss
from utils.utils import *
from sksurv.metrics import concordance_index_censored
from torch.nn.utils.rnn import pad_sequence
import dhg
from HGAT import H_GNN
import numpy as np
if not hasattr(np, 'typeDict'):
    np.typeDict = np.sctypeDict


def create_save_dir(args):
    print(args.base_save_dir)
    dir1 = f'{args.arch}'
    dir2 = f'Fold_{args.fold}_internal_{args.mask_value}'
    # dir2 = f"Fold_{args.fold}_{args.discover_cohort}_{args.mask_value}"
    dir3 = f"{args.dataset}_external"
    # dir3 = f"{args.dataset}"
    # dir4 = f"num_hyperedge_{args.Num_hyperedge}"
    # if "MIX" in args.split_dir:
    #     dir5 = f"internal_{args.discover_cohort}_Loss_{args.loss}"
    # else:
    #     dir5 = f"external_{args.discover_cohort}_Loss_{args.loss}"
    args.save_dir = str(Path(args.base_save_dir) / dir1 / dir3 / dir2)
    # args.save_dir = str(Path(args.base_save_dir) / dir1 / dir5 / dir2 / dir3)
    # args.save_dir = str(Path(args.base_save_dir) / dir1 / dir4 )
    print(f"save_dir: {args.save_dir}")


def get_datasets(args):
    print(f"train_data: {args.train_data}")
    if args.task == 'task_1_tumor_vs_normal':
        args.n_classes = 2
        dataset = Generic_MIL_Dataset(csv_path='dataset_csv/tumor_vs_normal_LUAD.csv',
                                      data_dir=os.path.join(args.data_root_dir, 'LUAD_prognosis_TCGA_uni_features'),
                                                     shuffle=False,
                                                     seed=args.seed,
                                                     print_info=True,
                                                     label_dict={'normal_tissue': 0, 'tumor_tissue': 1},
                                                     patient_strat=True,
                                                     ignore=[])

    elif args.task == 'task_2_tumor_subtyping':
        args.n_classes = 3
        dataset = Generic_MIL_Dataset(csv_path='dataset_csv/tumor_subtyping_dummy_clean.csv',
                                                     shuffle=False,
                                                     seed=args.seed,
                                                     print_info=True,
                                                     label_dict={'subtype_1': 0, 'subtype_2': 1, 'subtype_3': 2},
                                                     patient_strat=True,
                                                     patient_voting='maj',
                                                     ignore=[])
    elif args.task == "task_3_prognosis":
        args.n_classes = 4  # 采用分箱法，分为四个箱子
        # print(os.path.join("/media/oasis/DATA_1/diagnosis_guided_prognosis/CLAM-master/heatmaps/heatmap_raw_results/HEATMAP_OUTPUT", "TCGA"))
        # assert 0==1, f""
        dataset = Generic_MIL_Dataset(csv_path=f'../dataset_csv/{args.dataset}/prognosis_MIX_BRCA_1.csv',
                                      data_dir=os.path.join(args.data_root_dir, args.dataset),
                                      mask_value=args.mask_value,
                                                     shuffle=False,
                                                     seed=args.seed,
                                                     print_info=True,
                                                     label_dict={"0": 0, '1': 1, '2': 2, '3': 3},
                                                     patient_strat=True,
                                                     ignore=[])

    else:
        raise NotImplementedError
    train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False,
                          csv_path='{}/splits_{}.csv'.format(args.split_dir, args.fold), combine_trainval=args.combine_trainval)
    if not test_dataset:
        # print(args.test_cohort)
        csv_path = f"../dataset_csv/{args.dataset}/prognosis_{args.test_cohort}_BRCA.csv"
        slide_data = pd.read_csv(csv_path)
        test_dataset = Generic_Split(slide_data,
                                     data_dir=os.path.join(args.data_root_dir, args.dataset),
                                     mask_value=args.mask_value,
                                     num_classes=args.n_classes)
    return train_dataset, val_dataset, test_dataset




def create_model(args):
    print(f"Creating model {args.arch}...")
    if args.arch == 'CLAM_SB':
        from models.CLAM import clam
        model = clam.CLAM_SB(
            gate=True,
            dropout=True,
            n_classes=args.n_classes,
            in_dim=args.model_dim
        )
    elif args.arch == 'ABMIL':
        from models.ABMIL import abmil
        model = abmil.ABMIL(
            dropout=0.25,
            act="relu",
            n_features=args.model_dim,
            n_classes=args.n_classes
        )
    elif args.arch == 'DSMIL':
        from models.DSMIL import dsmil
        model = dsmil.build_dsmil(
            dim_feat=args.model_dim,
            num_classes=args.n_classes
        )
    elif args.arch == 'HGSurvNet':
        from models.HGSurvNet import hgsurv
        model = hgsurv.HGSurvNet(
            in_dim=args.model_dim,
            HGCN_in_dim=1024,
            n_hid=2048,
            out_dim=1024,
            num_classes=args.n_classes
        )
    elif args.arch == "HGAT":
        model = H_GNN.HGAT(
            in_channels=args.model_dim,
            hid_channels=args.HGAT_hidden_dim,
            out_channels=args.HGAT_out_dim,
            atten_channels=args.HGAT_atten_dim,
            n_classes=args.n_classes
        )
    elif args.arch == "TransMIL":
        from models.TransMIL import transmil
        model = transmil.TransMIL(
            n_classes=args.n_classes,
            dropout=0.25,
            act="relu",
            n_features=args.model_dim
        )
    elif args.arch == "RRTMIL":
        from models.RRTMIL import rrtmil
        model = rrtmil.RRT(
            n_classes=args.n_classes,
            epeg_k=15,
            crmsa_k=3,
            input_dim=args.model_dim,
            mlp_dim=384,
            region_num=16
        )
    elif args.arch == "Patch_GCN":
        from models.Patch_GCN import patch_gcn
        model = patch_gcn.PatchGCN_Surv()
    elif args.arch == "SlideGraph+":
        from models.SlideGraph import slidegraph
        model = slidegraph.GNN(
            dim_features=args.model_dim,
            dim_target=args.n_classes,
            layers=[64, 64, 32],#for adopting to survival prediction, we proporly change the hyperparameters from [16, 16, 8] in the official code
            # for showing the best performance of comparative models
            dropout=0.5,
            pooling='mean',
            conv='EdgeConv',
            aggr='max'
        )
    elif args.arch == "GDFMIL":
        from models.GDFMIL import gdf_mil
        model = gdf_mil.GDF_MIL(
            in_dim=args.model_dim,
            num_classes=args.n_classes

        )
    else:
        raise ValueError(f'args.arch error, {args.arch}. ')
    model = model.to(args.device)

    assert model is not None, "creating model failed. "
    # print(f"fc Total params: {sum(p.numel() for p in fc.parameters()) / 1e6:.2f}M")
    print(f"model Total params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f'model:{model}')
    return model

def get_criterion(args):
    if args.loss == 'CrossEntropyLoss':
        criterion = nn.CrossEntropyLoss(weight=torch.Tensor([0.3, 0.7])).cuda()

    else:
        criterion = define_loss(args)
    return criterion


def get_optimizer(args, model):
    params = [{'params': model.parameters(), 'lr': args.HGAT_lr}]
    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(params,
                                    lr=0,  # specify in params
                                    momentum=args.momentum,
                                    nesterov=args.nesterov,
                                    weight_decay=args.HGAT_decay)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(params, betas=(args.beta1, args.beta2), weight_decay=args.HGAT_decay)
    else:
        raise NotImplementedError
    return optimizer


def get_scheduler(args, optimizer):
    if optimizer is None:
        return None
    if args.scheduler == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    elif args.scheduler == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup, eta_min=1e-6)
    elif args.scheduler is None:
        scheduler = None
    else:
        raise ValueError
    return scheduler


# Train Model Functions ------------------------------------------------------------------------------------------------

def train_HGAT(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_HGAT...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_censorship_e_list, batch_label_e_list, batch_hazard_e_list, batch_S_e_list, batch_risk_e_list, batch_pesude_S_list = [], [], [], [], [], []
    batch_censorship_g_list, batch_label_g_list, batch_hazard_g_list, batch_S_g_list = [], [], [], []
    # clinical_datas_list, outputs_list = [], []
    eliminated_slide = []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        label =  label.to(args.device)
        # S_list = []
        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()


        features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction( attention_scores[0], features, coords=coords[0], args=args)
        features = features.to(args.device)
        if args.test_cohort:
            features = normalize_slide_level_feature(features)
        num_vertice = features.shape[0]
        # if num_vertice < 100 or len(edge_weights) < 2:
        #     eliminated_slide.append(slide_id)
        #     continue
        # print(edge_weights)
        # num_vertice = features.shape[0]
        hgs = dhg.Hypergraph(num_vertice, construction, edge_weights)
        # hgs = dhg.Hypergraph(num_vertice, construction[0].tolist(), device=args.device)
        # print(hgs.device)
        # construction, diag_atten_scores = hgs.e  # 去除重复边后的结构与评分
        # print(diag_atten_scores)
        # assert 0==1, f""
        # if not args.use_diag_weights:
        #     hgs = dhg.Hypergraph(num_vertice, construction, device=args.device)
        e_logits, _ = model(features, hgs, torch.tensor(patch_attention))
        # print(e_logits.shape, g_logits.shape)
        hazards_e = torch.sigmoid(e_logits)
        S_e = torch.cumprod(1 - hazards_e, dim=1)
        # for rank loss
        # risk_e = regression_scores#-torch.sum(S_e, dim=-1)
        # pesude_S = -np.array(diag_atten_scores)  #in cox_loss, longer survival time means lower risk, thus we use negative diagnosis attention_scores to replace it.
        # Because tumor tissue means shorter survival time and higher risk than normal tissue

        # hazards_g = torch.sigmoid(g_logits)
        # S_g = torch.cumprod(1 - hazards_g, dim=1)


        batch_hazard_e_list.append(hazards_e)
        batch_S_e_list.append(S_e)
        batch_censorship_e_list.append(Censorship.repeat(len(S_e)))
        batch_label_e_list.append(label.repeat(len(S_e)))
        # batch_risk_e_list.append(risk_e)
        # batch_pesude_S_list.append(pesude_S)


        # batch_hazard_g_list.append(hazards_g)
        # batch_S_g_list.append(S_g)
        # batch_censorship_g_list.append(Censorship)
        # batch_label_g_list.append(label)


        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards_e = torch.cat(batch_hazard_e_list, dim=0)
            batch_S_e = torch.cat(batch_S_e_list, dim=0)
            batch_label_e = torch.cat(batch_label_e_list, dim=0)
            batch_censorship_e = torch.cat(batch_censorship_e_list, dim=0)
            # batch_hazards_g = torch.cat(batch_hazard_g_list, dim=0)
            # batch_S_g = torch.cat(batch_S_g_list, dim=0)
            # batch_label_g = torch.cat(batch_label_g_list, dim=0)
            # batch_censorship_g = torch.cat(batch_censorship_g_list, dim=0)
            # print(batch_hazards_g.shape, batch_censorship_g.shape, batch_S_g.shape)

            # e_rank_loss = criterion[1](hazards=batch_risk_e_list, S=batch_pesude_S_list)
            e_loss = criterion(hazards=batch_hazards_e, S=batch_S_e, Y=batch_label_e, c=batch_censorship_e)
            # g_loss = criterion[0](hazards=batch_hazards_g, S=batch_S_g, Y=batch_label_g, c=batch_censorship_g)
            # print(e_loss, e_rank_loss)

            loss = e_loss / 24
            # print(loss)
            torch.autograd.set_detect_anomaly(True)

            loss.backward()
            if (data_idx + 1) % 24 == 0 or data_idx+1==length:
                optimiser.step()
                optimiser.zero_grad()

            losses.update(loss.data.item(), len(batch_label_e_list))
            batch_censorship_e_list, batch_label_e_list, batch_hazard_e_list, batch_S_e_list, batch_risk_e_list, batch_pesude_S_list = [], [], [], [], [], []
            batch_censorship_g_list, batch_label_g_list, batch_hazard_g_list, batch_S_g_list = [], [], [], []

        # risk = -torch.sum(S, dim=-1).detach()
        risk_e = -torch.sum(S_e, dim=-1).detach()
        # risk_g = -torch.sum(S_g, dim=-1).detach()
        # print(risk_e)
        risk = torch.mean(risk_e, dim=-1).unsqueeze(0) #+ risk_g.unsqueeze(0)
        # weights = torch.Tensor(diag_atten_scores).view(len(diag_atten_scores),1)
        # # print(risk_e.shape)
        # risk = torch.mm(risk_e.unsqueeze(0), weights.to(device))
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    # print(all_risk_scores)
    # print(len(all_risk_scores))
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # print(eliminated_slide)
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_HGAT(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        diag_attention_list = []
        construction_list = []
        coords_list = []
        prog_attention_list = []
        actual_label_list = []
        pred_label_list = []
        eliminated_slide = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)
            label = label.cuda()
            Censorship = Censorship.cuda()
            Event_time = Event_time.cuda()
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            # 利用dhg包构造超图实例
            features, construction, edge_weights, patch_attention, diag_atten_scores, deleted_index = hypergraph_construction(attention_scores[0], features, coords[0], args=args)
            # print(deleted_index.shape)
            features = features.to(args.device)
            # if args.test_cohort: # cross-domain test
            #     features = normalize_slide_level_feature(features)
            num_vertice = features.shape[0]

            # num_vertice = features.shape[0]
            hgs = dhg.Hypergraph(num_vertice, construction)
            # hgs = dhg.Hypergraph(num_vertice, construction[0].tolist(), device=args.device)
            # if not args.use_diag_weights:
            #     hgs = dhg.Hypergraph(num_vertice, construction, device=args.device)
            e_logits, regression_scores = model(features, hgs, torch.tensor(patch_attention))
            hazards_e = torch.sigmoid(e_logits)
            S_e = torch.cumprod(1 - hazards_e, dim=1)

            # risk_e = regression_scores#-torch.sum(S_e, dim=-1)
            # pesude_S = -np.array(diag_atten_scores)
            # hazards_g = torch.sigmoid(g_logits)
            # S_g = torch.cumprod(1 - hazards_g, dim=1)
            # print(risk_e.shape, true_order.shape)
            # e_rank_loss = criterion[1](hazards=risk_e, S=pesude_S)
            e_loss = criterion(hazards=hazards_e, S=S_e, Y=label.repeat(len(hazards_e)),
                             c=Censorship.repeat(len(hazards_e)))
            # g_loss = criterion[0](hazards=hazards_g, S=S_g, Y=label, c=Censorship)
            loss =  e_loss
            # x_view = mixup(x_view, args.alpha)[0]

            #
            # if len(hazards.shape) < 2:
            #     hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            # loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk_e = -torch.sum(S_e, dim=-1).detach()
            # risk_g = -torch.sum(S_g, dim=-1).detach()
            risk = torch.mean(risk_e, dim=-1).unsqueeze(0) #+ risk_g.unsqueeze(0)
            # weights = torch.Tensor(diag_atten_scores).view(len(diag_atten_scores), 1)
            # risk = torch.mm(risk_e.unsqueeze(0), weights.to(device))
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])
            # for visualization
            if args.save_atten:
                diag_attention_list.append(diag_atten_scores)
                construction_list.append(construction)
                prog_attention_list.append(risk_e.cpu().numpy())
                coords_list.append(coords)

        # print(eliminated_slide)
        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
        # acc, auc, precision, recall, f1_score = get_metrics(g_outs, labels)
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        if args.save_atten:

            group_map_save_path = os.path.join(Path(args.save_dir), 'XY_groupmap.npz')
            asset_dict = {'slide_ids': slide_id_list, 'coords': coords_list, 'diag_attentions': diag_attention_list,
                          'constructions': construction_list, 'prog_attentions': prog_attention_list}
            np.savez(file=group_map_save_path,
                     slide_ids=slide_id_list,
                     coords=coords_list,
                     prog_attentions=prog_attention_list, # 保存每条边的风险值
                     censorships=all_censorships,
                     event_times=all_event_times,
                     constructions=construction_list,
                     diag_attentions=diag_attention_list
                     )
    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_CLAM(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_CLAM...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
            attention_scores[0], features, coords=coords[0], args=args)
        features, label = features.to(args.device), label.to(args.device)
        # features = normalize_slide_level_feature(features)
        # S_list = []

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(features)#hazards是模型为每个样本预测的在每个时间段的风险,S为样本能活过几个时间节点的生存值
        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)
        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape)
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)
            # print(loss)
            loss = loss / 16

            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []
        # S = torch.cat(S_list, dim=0)
        # # print(S.shape)
        # S = torch.mean(S, dim=0)
        #
        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_CLAM(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)

            features, construction, edge_weights, patch_attention, diag_atten_scores, deleted_index = hypergraph_construction(
                attention_scores[0], features, coords=coords[0], args=args)
            features, label = features.to(args.device), label.to(args.device)
            # features = normalize_slide_level_feature(features)
            Censorship = Censorship.to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            hazards, S = model(features)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
        # acc, auc, precision, recall, f1_score = get_metrics(g_outs, labels)
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        # logging.info(f"In vaild, clinical_datas is {clinical_datas}\n g_outs is {g_outs}")
    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_DSMIL(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_DSMIL...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_ins_list, batch_label_ins_list, batch_censorship_bag_list, batch_label_bag_list, batch_hazard_ins_list, \
        batch_hazard_bag_list, batch_S_ins_list, batch_S_bag_list = [], [], [], [], [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
            attention_scores[0], features, coords=coords[0], args=args)
        features, label = features.to(args.device), label.to(args.device)
        # features = normalize_slide_level_feature(features)
        # S_list = []

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_ins_list.append(Censorship.repeat(features.shape[0]))
        batch_label_ins_list.append(label.repeat(features.shape[0]))
        batch_censorship_bag_list.append(Censorship)
        batch_label_bag_list.append(label)

        logits_ins, logits_bag = model(features)#hazards是模型为每个样本预测的在每个时间段的风险,S为样本能活过几个时间节点的生存值
        hazards_ins = torch.sigmoid(logits_ins)
        S_ins = torch.cumprod(1 - hazards_ins, dim=1)
        hazards_bag = torch.sigmoid(logits_bag)
        S_bag = torch.cumprod(1 - hazards_bag, dim=1)

        if len(S_ins.shape) < 2:
            hazards_ins, S_ins = hazards_ins.unsqueeze(0), S_ins.unsqueeze(0)
            hazards_bag, S_bag = hazards_bag.unsqueeze(0), S_bag.unsqueeze(0)
        # hazards = hazards
        # S = S
        # print(hazards.shape, S.shape)
        batch_hazard_ins_list.append(hazards_ins)
        batch_S_ins_list.append(S_ins)
        batch_hazard_bag_list.append(hazards_bag)
        batch_S_bag_list.append(S_bag)

        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards_ins = torch.cat(batch_hazard_ins_list, dim=0)
            batch_S_ins = torch.cat(batch_S_ins_list, dim=0)
            batch_hazards_bag = torch.cat(batch_hazard_bag_list, dim=0)
            batch_S_bag = torch.cat(batch_S_bag_list, dim=0)
            # print(batch_S.shape)
            batch_label_ins = torch.cat(batch_label_ins_list, dim=0)
            batch_label_bag = torch.cat(batch_label_bag_list, dim=0)
            batch_censorship_ins = torch.cat(batch_censorship_ins_list, dim=0)
            batch_censorship_bag = torch.cat(batch_censorship_bag_list, dim=0)
            # print(batch_hazards_ins.shape, batch_censorship_ins.shape, batch_S_ins.shape)
            # print(batch_hazards_bag.shape, batch_censorship_bag.shape, batch_S_bag.shape)
            loss = criterion(hazards=batch_hazards_ins, S=batch_S_ins, Y=batch_label_ins, c=batch_censorship_ins)
            loss = loss + criterion(hazards=batch_hazards_bag, S=batch_S_bag, Y=batch_label_bag, c=batch_censorship_bag)
            # print(loss)
            loss = loss / 16
            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label_bag.shape[0])
            batch_censorship_ins_list, batch_label_ins_list, batch_censorship_bag_list, batch_label_bag_list, batch_hazard_ins_list, \
                batch_hazard_bag_list, batch_S_ins_list, batch_S_bag_list = [], [], [], [], [], [], [], []
        # S = torch.cat(S_list, dim=0)
        # # print(S.shape)
        # S = torch.mean(S, dim=0)
        #
        risk = -torch.sum(S_bag, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_DSMIL(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)

            features, construction, edge_weights, patch_attention, diag_atten_scores, deleted_index = hypergraph_construction(
                attention_scores[0], features, coords=coords[0], args=args)
            features, label = features.to(args.device), label.to(args.device)
            # features = normalize_slide_level_feature(features)
            Censorship = Censorship.to(args.device)
            Event_time = Event_time.to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            logits_ins, logits_bag = model(features)  # hazards是模型为每个样本预测的在每个时间段的风险,S为样本能活过几个时间节点的生存值
            hazards_ins = torch.sigmoid(logits_ins)
            S_ins = torch.cumprod(1 - hazards_ins, dim=1)
            hazards_bag = torch.sigmoid(logits_bag)
            S_bag = torch.cumprod(1 - hazards_bag, dim=1)
            if len(S_bag.shape) < 2:
                # hazards_ins, S_ins = hazards_ins.unsqueeze(0), S_ins.unsqueeze(0)
                hazards_bag, S_bag = hazards_bag.unsqueeze(0), S_bag.unsqueeze(0)
            # print(hazards_ins.shape, hazards_bag.shape, label.shape, Censorship.shape)
            loss = criterion(hazards=hazards_ins, S=S_ins, Y=label.repeat(hazards_ins.shape[0]), c=Censorship.repeat(hazards_ins.shape[0]))
            loss = loss + criterion(hazards=hazards_bag, S=S_bag, Y=label, c=Censorship)

            losses.update(loss.data.item())

            risk = -torch.sum(S_bag, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
        # acc, auc, precision, recall, f1_score = get_metrics(g_outs, labels)
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        # logging.info(f"In vaild, clinical_datas is {clinical_datas}\n g_outs is {g_outs}")
    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_Patch_GCN(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    from models.SlideGraph import features_to_graph
    print(f"train_Patch_GCN...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (G, label, Censorship, Event_time, slide_id) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        # G = features_to_graph.graph_construction(features, coords[0], label)
        G, label = G[0].to(args.device), label.to(args.device)
        # G.x = normalize_slide_level_feature(G.x)
        # features, label, edge_index = features.to(args.device), label.to(args.device), edge_index.to(args.device)
        # S_list = []

        assert len(G.x.shape) == 2, f"{G.x.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S, _, _ = model(G)

        batch_hazard_list.append(hazards)
        batch_S_list.append(S)

        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape)
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)
            # print(loss)
            loss = loss / 16
            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []
        # S = torch.cat(S_list, dim=0)
        # # print(S.shape)
        # S = torch.mean(S, dim=0)
        #
        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_Patch_GCN(args, test_loader, model, criterion):
    from models.SlideGraph import features_to_graph
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (G, label, Censorship, Event_time, slide_id) in enumerate(test_loader):
            # print(case_id)
            # G = features_to_graph.graph_construction(features, coords[0], label)
            G, label = G[0].to(args.device), label.to(args.device)
            # G.x = normalize_slide_level_feature(G.x)

            Censorship = Censorship.to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)

            hazards, S, _, _ = model(G)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
        # acc, auc, precision, recall, f1_score = get_metrics(g_outs, labels)
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        # logging.info(f"In vaild, clinical_datas is {clinical_datas}\n g_outs is {g_outs}")
    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_TransMIL(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_TransMIL...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))
        features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
            attention_scores[0], features, coords=coords[0], args=args)
        features, label = features.to(args.device), label.to(args.device)
        # S_list = []

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(features)#hazards是模型为每个样本预测的在每个时间段的风险,S为样本能活过几个时间节点的生存值


        # hazards = hazards
        # S = S
        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)

        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape)
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)

            loss = loss / 16
            # print(loss)

            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx+1==length:
                optimiser.step()
                optimiser.zero_grad()

            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []
        # S = torch.cat(S_list, dim=0)
        # # print(S.shape)
        # S = torch.mean(S, dim=0)
        #
        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_TransMIL(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
                attention_scores[0], features, coords=coords[0], args=args)
            features, label = features.to(args.device), label.to(args.device)
            Censorship = Censorship.to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            hazards, S = model(features)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()

        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_ABMIL(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_ABMIL...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))
        features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
            attention_scores[0], features, coords=coords[0], args=args)
        features, label = features.to(args.device), label.to(args.device)

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(features)


        # hazards = hazards
        # S = S
        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)
        # optimiser.zero_grad()
        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape)
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)
            # print(loss)
            loss = loss / 16
            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []

        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()

    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return losses.avg, c_index.item()

def test_ABMIL(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)

            features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
                attention_scores[0], features, coords=coords[0], args=args)
            features, label = features.to(args.device), label.to(args.device)
            Censorship = Censorship.unsqueeze(0).to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            hazards, S = model(features)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()

        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_RRTMIL(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_RRTMIL...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        features, construction, edge_weights, patch_attention, diag_atten_scores, _ = hypergraph_construction(
            attention_scores[0], features, coords=coords[0], args=args)
        features, label = features.to(args.device), label.to(args.device)

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(features)


        # hazards = hazards
        # S = S
        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)
        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape)
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)
            # print(loss)
            loss = loss / 16
            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []
        # S = torch.cat(S_list, dim=0)
        # # print(S.shape)
        # S = torch.mean(S, dim=0)
        #
        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_RRTMIL(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)
            features, construction, edge_weights, patch_attention, diag_atten_scores, deleted_index = hypergraph_construction(
                attention_scores[0], features, coords=coords[0], args=args)
            features, label = features.to(args.device), label.to(args.device)

            Censorship = Censorship.unsqueeze(0).to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            hazards, S = model(features)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()

        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_GDFMIL(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_GDFMIL...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        features, construction, edge_weights, patch_attention, diag_atten_scores, deleted_index = hypergraph_construction(
            attention_scores[0], features, coords=coords[0], args=args)
        features, label = features.to(args.device), label.to(args.device)

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(features)


        # hazards = hazards
        # S = S
        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)
        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)

            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)

            loss = loss / 16
            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []

        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_GDFMIL(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)
            features, construction, edge_weights, patch_attention, diag_atten_scores, deleted_index = hypergraph_construction(
                attention_scores[0], features, coords=coords[0], args=args)
            features, label = features.to(args.device), label.to(args.device)

            Censorship = Censorship.unsqueeze(0).to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)

            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            hazards, S = model(features)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()

        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list


def train_SlideGraph(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    from models.SlideGraph import features_to_graph
    print(f"train_SlideGraph+...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (G, label, Censorship, Event_time, attention_scores, slide_id, _) in enumerate(train_loader):
        # print(features.shape, label, Censorship, Event_time, type(attention_scores[0]))

        # G = features_to_graph.graph_construction(features, coords[0], label)
        G, label = G[0].to(args.device), label.to(args.device)

        assert len(G.x.shape) == 2, f"{G.x.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(G)


        # hazards = hazards
        # S = S
        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)

        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape)
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)
            loss = loss / 16

            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []
        # S = torch.cat(S_list, dim=0)
        # # print(S.shape)
        # S = torch.mean(S, dim=0)
        #
        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])

    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()
    # print(all_censorships)
    # assert 0==1, f""
    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_SlideGraph(args, test_loader, model, criterion):
    from models.SlideGraph import features_to_graph
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (G, label, Censorship, Event_time, attention_scores, slide_id, coords) in enumerate(test_loader):
            # print(case_id)
            # G = features_to_graph.graph_construction(features, coords[0], label)
            G, label = G[0].to(args.device), label.to(args.device)
            # features, label = features.to(args.device), label.to(args.device)
            Censorship = Censorship.to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)

            hazards, S = model(G)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
        # acc, auc, precision, recall, f1_score = get_metrics(g_outs, labels)
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        # logging.info(f"In vaild, clinical_datas is {clinical_datas}\n g_outs is {g_outs}")
    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

def train_HGSurvNet(args, epoch, train_loader, model, criterion, optimiser, scheduler):
    print(f"train_HGSurvNet...")
    length = len(train_loader)
    # train_set.shuffle()

    losses = AverageMeter()

    model.train()

    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    progress_bar = tqdm(range(length))
    batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
    batch_idx = 0
    # clinical_datas_list, outputs_list = [], []
    for data_idx, (features, label, Censorship, Event_time, construction, slide_id, _) in enumerate(train_loader):

        features, label = features.to(args.device), label.to(args.device)
        # print(features.shape, construction[0].shape)
        # S_list = []

        assert len(features.shape) == 2, f"{features.shape}"
        Censorship = Censorship.to(args.device)
        Event_time = Event_time.to(args.device)
        # Label = Label.to(args.device)
        # metrics = concordance_index().cuda()

        num_vertice = features.shape[0]
        hg = dhg.Hypergraph(num_vertice, construction[0].tolist(), device=args.device)
        assert hg.H.shape[0] == num_vertice, f""
        batch_censorship_list.append(Censorship)
        batch_label_list.append(label)

        hazards, S = model(features, hg)

        # print(hazards.shape, S.shape)
        batch_hazard_list.append(hazards)
        batch_S_list.append(S)
        if (data_idx+1) % args.effective_bs == 0 or data_idx+1==length:
            batch_hazards = torch.cat(batch_hazard_list, dim=0)
            batch_S = torch.cat(batch_S_list, dim=0)
            # print(batch_S.shape)
            batch_label = torch.cat(batch_label_list, dim=0)
            batch_censorship = torch.cat(batch_censorship_list, dim=0)
            # print(batch_hazards.shape, batch_censorship.shape, batch_S.shape, batch_label.shape[0])
            loss = criterion(hazards=batch_hazards, S=batch_S, Y=batch_label, c=batch_censorship)
            # print(loss)

            loss.backward()
            if (data_idx + 1) % 16 == 0 or data_idx + 1 == length:
                optimiser.step()
                optimiser.zero_grad()
            losses.update(loss.data.item(), batch_label.shape[0])
            batch_label_list, batch_hazard_list, batch_S_list, batch_censorship_list = [], [], [], []

        risk = -torch.sum(S, dim=-1).detach()
        # # save the last outputs
        all_censorships.append(Censorship)
        all_event_times.append(Event_time)
        all_risk_scores.append(risk)
        progress_bar.set_description(
            f"Train Epoch: {epoch + 1:2}/{args.epochs:2}. Iter: {data_idx:3}/{length:3}. "
            f"Loss: {losses.avg:.4f}. "
        )
        progress_bar.update(label.shape[0])


    progress_bar.close()
    if scheduler is not None and epoch >= args.warmup:
        scheduler.step()

    all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
    all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
    all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    # logging.info(f"In epoch{epoch}, labels is {labels}\n g_outs is {g_outs}")
    return losses.avg, c_index.item()

def test_HGSurvNet(args, test_loader, model, criterion):
    losses = AverageMeter()

    model.eval()
    with torch.no_grad():
        # batch_censorship_list, batch_label_list, batch_hazard_list, batch_S_list = [], [], [], []
        all_risk_scores = []
        all_censorships = []
        all_event_times = []
        slide_id_list = []
        for data_idx, (features, label, Censorship, Event_time, construction, slide_id, _) in enumerate(test_loader):
            # print(case_id)

            features, label = features.to(args.device), label.to(args.device)
            Censorship = Censorship.to(args.device)
            Event_time = Event_time.unsqueeze(0).to(args.device)
            # batch_censorship_list.append(Censorship)
            # batch_label_list.append(label)
            # print(features.shape)
            num_vertice = features.shape[0]
            hg = dhg.Hypergraph(num_vertice, construction[0].tolist(), device=args.device)
            hazards, S = model(features, hg)
            if len(hazards.shape) < 2:
                hazards, S = hazards.unsqueeze(0), S.unsqueeze(0)
            # print(hazards.shape, Censorship.shape, S.shape, label.shape[0])
            loss = criterion(hazards=hazards, S=S, Y=label, c=Censorship)
            # print(loss)
            losses.update(loss.data.item())

            risk = -torch.sum(S, dim=-1).detach()
            # save the last outputs
            all_censorships.append(Censorship)
            all_event_times.append(Event_time)
            all_risk_scores.append(risk)
            slide_id_list.append(slide_id[0])

        all_censorships = np.array(torch.cat(all_censorships, dim=0).cpu()).flatten()
        all_event_times = np.array(torch.cat(all_event_times, dim=0).cpu()).flatten()
        all_risk_scores = np.array(torch.cat(all_risk_scores, dim=0).cpu()).flatten()
        # acc, auc, precision, recall, f1_score = get_metrics(g_outs, labels)
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    return losses.avg, c_index.item(), all_censorships, all_event_times, all_risk_scores, slide_id_list

# Basic Functions ------------------------------------------------------------------------------------------------------
def train(args, train_loader, valid_loader, model, criterion, optimizer, scheduler, tb_writer):
    # Init variables
    save_dir = args.save_dir

    best_train_ci = BestVariable(order='max')
    best_valid_ci = BestVariable(order='max')
    # best_test_ci = BestVariable(order='max')
    # best_test_TCGA_ci = BestVariable(order='max')

    best_train_loss = BestVariable(order='min')
    best_valid_loss = BestVariable(order='min')
    # best_test_loss = BestVariable(order='min')

    best_score = BestVariable(order='max')
    final_loss, final_ci, final_epoch = 0., 0., 0
    final_TCGA_loss, final_TCGA_ci, final_TCGA_epoch = 0., 0., 0.
    header = ['epoch', 'train', 'valid', 'best_train', 'best_valid']
    # header = ['epoch', 'train', 'valid', 'best_train', 'best_valid']
    losses_csv = CSVWriter(filename=Path(save_dir) / 'losses.csv', header=header)
    cis_csv = CSVWriter(filename=Path(save_dir) / 'cis.csv', header=header)
    # TCGA_results_csv = CSVWriter(filename=Path(save_dir) / 'TCGA_results.csv',
    #                              header=['epoch', 'final_epoch', 'final_loss', 'final_ci'])

    ci_best_model = copy.deepcopy({'state_dict': model.state_dict()})
    loss_best_model = copy.deepcopy({'state_dict': model.state_dict()})
    early_stop = EarlyStop(max_num_accordance=args.patience) if args.patience is not None else None
    try:
        for epoch in range(args.epochs):
            print("lr:")
            if optimizer is not None:
                for k, group in enumerate(optimizer.param_groups):
                    print(f"group[{k}]: {group['lr']}")

            train_loss, train_ci = TRAIN[args.arch](args, epoch, train_loader, model, criterion, optimizer, scheduler)
            valid_loss, valid_ci, *_ = TEST[args.arch](args, valid_loader, model, criterion)

            # test_loss, test_ci, *_ = TEST[args.arch](args, test_loader, model, criterion)
            # Write to tensorboard
            if tb_writer is not None:
                tb_writer.add_scalar('train/train_loss', train_loss, epoch)
                tb_writer.add_scalar('train/train_ci', train_loss, epoch)
                tb_writer.add_scalar('val/valid_loss', valid_loss, epoch)
                tb_writer.add_scalar('val/valid_ci', valid_loss, epoch)

            # Choose the best result
            is_ci_best = best_valid_ci.compare(valid_ci)
            is_loss_best = best_valid_loss.compare(valid_loss)


            # Compute best result
            best_train_ci.compare(train_ci, epoch + 1, inplace=True)
            best_valid_ci.compare(valid_ci, epoch + 1, inplace=True)
            # best_test_ci.compare(test_ci, epoch + 1, inplace=True)
            # best_test_TCGA_ci.compare(test_TCGA_ci, epoch + 1, inplace=True)

            best_train_loss.compare(train_loss, epoch + 1, inplace=True)
            best_valid_loss.compare(valid_loss, epoch + 1, inplace=True)
            # best_test_loss.compare(test_loss, epoch + 1, inplace=True)
            # best_test_TCGA_loss.compare(test_TCGA_loss, epoch + 1, inplace=True)

            # best_train_auc.compare(train_auc, epoch + 1, inplace=True)
            # best_valid_auc.compare(valid_auc, epoch + 1, inplace=True)
            # best_test_XY_auc.compare(test_XY_auc, epoch + 1, inplace=True)
            # best_test_TCGA_auc.compare(test_TCGA_auc, epoch + 1, inplace=True)

            state = {
                'epoch': epoch + 1,
                'learning_rate': group['lr'],
                'model_state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict() if optimizer else None,
            }
            if is_ci_best:
                ci_best_model = copy.deepcopy(state)
                if args.save_model:
                    save_checkpoint(state, str(save_dir), is_ci_best,"CI")

            if is_loss_best:
                loss_best_model = copy.deepcopy(state)
                if args.save_model:
                    save_checkpoint(state, str(save_dir), is_ci_best,"loss")


            # Save
            losses_csv.write_row([epoch + 1, train_loss, valid_loss,# test_loss,
                                  (best_train_loss.best, best_train_loss.epoch),
                                  (best_valid_loss.best, best_valid_loss.epoch)])
                                  # (best_test_loss.best, best_test_loss.epoch)])
                                  # (best_test_TCGA_loss.best, best_test_TCGA_loss.epoch)])
            cis_csv.write_row([epoch + 1, train_ci, valid_ci, #test_ci,
                                (best_train_ci.best, best_train_ci.epoch),
                                (best_valid_ci.best, best_valid_ci.epoch)])
                                # (best_test_ci.best, best_test_ci.epoch)])
                                # (best_test_TCGA_ci.best, best_test_TCGA_ci.epoch)])

            print(
                f"Train CI: {train_ci:.4f}, Best: {best_train_ci.best:.4f}, Epoch: {best_train_ci.epoch:2}, "
                f"Loss: {train_loss:.4f}, Best: {best_train_loss.best:.4f}, Epoch: {best_train_loss.epoch:2}\n"
    
                f"Valid CI: {valid_ci:.4f}, Best: {best_valid_ci.best:.4f}, Epoch: {best_valid_ci.epoch:2}, "
                f"Loss: {valid_loss:.4f}, Best: {best_valid_loss.best:.4f}, Epoch: {best_valid_loss.epoch:2}\n"


            )

            # Early Stop
            if early_stop is not None:
                early_stop.update((best_valid_loss.best))
                if early_stop.is_stop():
                    break
            print(f"Epoch {epoch}: Allocted {torch.cuda.memory_allocated()/1024**2:.2f} MB")
            torch.cuda.empty_cache()  # 清理显存碎片
            collect()
    except Exception as e:
        print(f"Error at epoch {epoch}: {e}")
        import traceback
        traceback.print_exc()
    if tb_writer is not None:
        tb_writer.close()

    return ci_best_model, loss_best_model

# after the hyperparameters are fixed, just train the model on combined training and validating dataset, then test the model
def only_train(args, train_loader, model, criterion, optimizer, scheduler, tb_writer):
    save_dir = args.save_dir
    for epoch in range(args.epochs):
        print("lr:")
        if optimizer is not None:
            for k, group in enumerate(optimizer.param_groups):
                print(f"group[{k}]: {group['lr']}")

        train_loss, train_ci = TRAIN[args.arch](args, epoch, train_loader, model, criterion, optimizer, scheduler)
        state = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict() if optimizer else None,
        }

        model_state = copy.deepcopy(state)
        if args.save_model:
            save_checkpoint(state, str(save_dir))
        print(
            f"Train CI: {train_ci:.4f}, Loss: {train_loss:.4f}")
    return model_state

def get_preds(censorships, event_times, risk_scores, case_id_list):
    # prob = torch.softmax(outputs_tensor, dim=1)
    pred = risk_scores
    preds = pd.DataFrame(columns=['Censorship', 'Event_time', 'risk_score'])
    # print(len(case_id_list))
    for i in range(len(case_id_list)):
        preds.loc[case_id_list[i]] = [
            censorships[i].item(),
            event_times[i].item(),
            pred[i].item(),
        ]
    preds.index.rename('case_id', inplace=True)

    return preds

def test(args, test_loader, model, criterion):
    model.eval()
    with torch.no_grad():
        loss, c_index, censorships, event_times, risk_scores, slide_id_list = \
            TEST[args.arch](args, test_loader, model, criterion)
        pred = risk_scores
        preds = pd.DataFrame(columns=['Censorship', 'Event_time', 'risk_score'])
        # print(slide_id_list)
        # preds['slide_id'] = slide_id_list
        for i in range(len(slide_id_list)):
            preds.loc[slide_id_list[i]] = [
                censorships[i],
                event_times[i],
                pred[i],
            ]
        preds.index.rename('slide_id', inplace=True)

    return loss, c_index, preds


def run(args):
    init_seeds(args.seed)

    if args.save_dir is None:
        create_save_dir(args)
    else:
        args.save_dir = str(Path(args.base_save_dir) / args.save_dir)
    args.save_dir = increment_path(Path(args.save_dir), exist_ok=args.exist_ok, sep='_')  # increment run
    # if not args.just_test:
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    if not args.device == 'cpu':
        # torch.cuda.set_device(0)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device)
        args.device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
        print(args.device)
    else:
        args.device = torch.device('cpu')

    # Dataset
    train_dataset, val_dataset, test_dataset = get_datasets(args)

    if not test_dataset:
        test_dataset = val_dataset
    train_loader = get_split_loader(train_dataset, training=True, testing=args.testing, weighted=args.weighted_sample)
    val_loader = get_split_loader(val_dataset, testing=args.testing)
    test_loader = get_split_loader(test_dataset, testing=args.testing)
    # args.num_data = train_length
    # args.eval_step = int(args.num_data / args.batch_size)
    # print(f"train_length: {train_length}, epoch_step: {args.num_data}, eval_step: {args.eval_step}")

    # for initialise GNN
    # args.GCN_hidden_dim = dim_patch
    # Model, Criterion, Optimizer and Scheduler
    model = create_model(args)
    criterion = get_criterion(args)
    optimizer = get_optimizer(args, model)
    scheduler = get_scheduler(args, optimizer)


    # Save arguments
    if not args.just_test:
        with open(Path(args.save_dir) / 'args.yaml', 'w') as fp:
            yaml.dump(vars(args), fp, sort_keys=False)
    print(args, '\n')

    # TensorBoard
    tb_writer = SummaryWriter(args.save_dir) if args.use_tensorboard else None

    # Start training
    if not args.just_test:
        if not args.combine_trainval:
            if args.Continue:
                saved_model = torch.load(args.checkpoint_path)
            # metric = filename.split('_')[0]
                model.load_state_dict(saved_model["model_state_dict"], strict=False)
            ci_best_model, loss_best_model = train(args, train_loader, val_loader, model, criterion, optimizer, scheduler, tb_writer)
            model.load_state_dict(ci_best_model['model_state_dict'])
            loss, c_index, preds = test(args, test_loader, model, criterion)
            # Save results
            preds.to_csv(str(Path(args.save_dir) / 'CI_pred_{}.csv'.format(args.test_cohort)))
            # TCGA_preds.to_csv(str(Path(args.save_dir) / 'pred_TCGA.csv'))
            final_res = pd.DataFrame(columns=['loss', 'c-index'])
            final_res.loc[f'seed{args.seed}'] = [loss, c_index]
            final_res.to_csv(str(Path(args.save_dir) / 'CI_final_{}_res.csv'.format(args.test_cohort)))

            model.load_state_dict(loss_best_model['model_state_dict'])
            loss, c_index, preds = test(args, test_loader, model, criterion)
            # Save results
            preds.to_csv(str(Path(args.save_dir) / 'Loss_pred_{}.csv'.format(args.test_cohort)))
            # TCGA_preds.to_csv(str(Path(args.save_dir) / 'pred_TCGA.csv'))
            final_res = pd.DataFrame(columns=['loss', 'c-index'])
            final_res.loc[f'seed{args.seed}'] = [loss, c_index]
            final_res.to_csv(str(Path(args.save_dir) / 'Loss_final_{}_res.csv'.format(args.test_cohort)))
        else:
            model_state = only_train(args, train_loader, model, criterion, optimizer, scheduler, tb_writer)
            model.load_state_dict(model_state['model_state_dict'])
            loss, c_index, preds = test(args, test_loader, model, criterion)
            # Save results
            preds.to_csv(str(Path(args.save_dir) / 'pred_{}.csv'.format(args.test_cohort)))
            # TCGA_preds.to_csv(str(Path(args.save_dir) / 'pred_TCGA.csv'))
            final_res = pd.DataFrame(columns=['loss', 'c-index'])
            final_res.loc[f'seed{args.seed}'] = [loss, c_index]
            final_res.to_csv(str(Path(args.save_dir) / 'final_{}_res.csv'.format(args.test_cohort)))
    else:
        best_model = torch.load(args.checkpoint_path, map_location=torch.device(args.device))
        filename = Path(args.checkpoint_path).stem
        metric = filename.split('_')[1]
        model.load_state_dict(best_model["model_state_dict"], strict=False)
        loss, c_index, preds = test(args, val_loader, model, criterion)

        # Save results
        preds.to_csv(str(Path(args.save_dir) / '{}_pred_valid.csv'.format(metric)))#, args.test_cohort
        # TCGA_preds.to_csv(str(Path(args.save_dir) / 'pred_TCGA.csv'))
        final_res = pd.DataFrame(columns=['loss', 'c-index'])
        final_res.loc[f'seed{args.seed}'] = [loss, c_index]
        final_res.to_csv(str(Path(args.save_dir) / '{}_final_valid_res.csv'.format(metric)))

    print(f'{final_res}\nPredicted Ending.\n')


def main():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--dataset', type=str, default='CRC',
                        help="dataset name")
    parser.add_argument('--test_cohort', type=str, default=None,
                        help="the name of independent test_set")
    parser.add_argument('--discover_cohort', type=str, default=None,
                        help="the name of discover_cohort for training and validating model")
    parser.add_argument('--data_root_dir', type=str, default='',
                        help="the data root dir used")
    parser.add_argument('--fold', type=int, default=0, help="")
    parser.add_argument('--task', type=str, default="task_3_prognosis", choices=["task_3_prognosis"], help="The name of task")
    parser.add_argument('--train_data', type=str, default='train', choices=['train', 'train_sub_per10'],
                        help="specify how much data used")
    parser.add_argument('--preload', action='store_true', default=False,
                        help="preload the patch features, default False")
    parser.add_argument('--split_dir', type=str,
                        default="",
                        help='manually specify the set of splits to use, '
                             + 'instead of infering from the task and label_frac argument (default: None)')
    # Train
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='path to the pretrained checkpoint')
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['Adam', 'SGD'],
                        help="specify the optimizer used, default Adam")
    parser.add_argument('--scheduler', type=str, default='CosineAnnealingLR', choices=[None, 'StepLR', 'CosineAnnealingLR'],
                        help="specify the lr scheduler used, default None")
    parser.add_argument('--batch_size', type=int, default=1,
                        help="the batch size for loading data")
    parser.add_argument('--effective_bs', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--nesterov', action='store_true', default=True)
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--warmup', default=0, type=float,
                        help="the number of epoch for training without lr scheduler, if scheduler is not None")
    parser.add_argument('--wdecay', default=1e-5, type=float,
                        help="the weight decay of optimizer")
    parser.add_argument('--picked_method', type=str, default='c-index',
                        help="the metric of picking best model from validation dataset")
    parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
    parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
    parser.add_argument('--patience', type=int, default=10,
                        help="if the loss not change during `patience` epochs, the training will early stop")
    parser.add_argument('--mask_value', type=float, default=0.3,
                        help="mask the patches with lower diagnosis attention scores than the value")
    parser.add_argument('--combine_trainval', action='store_true', default=False)

    # Architecture
    parser.add_argument('--arch', default='HGAT', type=str, choices=MODELS, help='model name')
    parser.add_argument('--n_classes', type=int, default=4)
    parser.add_argument('--model_dim', type=int, default=1024)
    parser.add_argument('--alpha', type=float, default=0.9)
    parser.add_argument('--use_diag_weights', action='store_true', default=False, help="if use diagnosis attentions as the hyperedge weights")
    # HGAT
    # parser.add_agrument('--split', type=int, default=split, help='train-test split used for the dataset'
    parser.add_argument('--HGAT_depth', type=int, default=2, help='The depth of HGATconv layers')
    parser.add_argument('--HGAT_hidden_dim', type=int, default=512, help='hidden dim of hidden layers')
    parser.add_argument('--HGAT_out_dim', type=int, default=384, help='the dim of graph_level feature')
    parser.add_argument('--HGAT_atten_dim', type=int, default=128, help='the dim of attention vector')
    parser.add_argument('--HGAT_dropout', type=float, default=0.25, help='dropout probability for HGAT hidden layer')
    parser.add_argument('--HGAT_lr', type=float, default=0.00005, help='learning rate')
    parser.add_argument('--HGAT_decay', type=float, default=0.00005, help='weight decay')
    parser.add_argument('--Num_hyperedge', type=int, default=2)
    parser.add_argument('--overlap_ratio', type=float, default=0.5,
                        help="the overlapping ratio of hyperedges, it affacts the information flow")
    # mamba config
    parser.add_argument('--mambamil_dim', type=int, default=128)
    parser.add_argument('--mambamil_rate', type=int, default=10)
    parser.add_argument('--mambamil_state_dim', type=int, default=16)
    parser.add_argument('--mambamil_layer', type=int, default=1)
    parser.add_argument('--mambamil_inner_layernorms', default=False, action='store_true')
    parser.add_argument('--mambamil_type', type=str, default=None,
                        choices=['Mamba', 'SRMamba', 'SimpleMamba'], help='mambamil_type')
    parser.add_argument('--model_type', type=str, default=None,
                        help='type of model (default: clam_sb, clam w/ single attention branch)')
    parser.add_argument('--survival', action='store_true', default=False)
    parser.add_argument('--pscan', default=True)
    parser.add_argument('--cuda_pscan', default=False, action='store_true')
    parser.add_argument('--mamba_2d', default=False, action='store_true')
    parser.add_argument('--mamba_2d_pad_token', '-p', type=str, default='zero',
                        choices=['zero', 'trainable'])
    parser.add_argument('--mamba_2d_patch_size', type=int, default=256)

    ## mambamil
    parser.add_argument('--reverse_ord', default=False, action='store_true')
    parser.add_argument('--pos_emb_type', default=None, choices=[None, 'linear'])
    parser.add_argument('--pos_emb_dropout', type=float, default=0.0)
    parser.add_argument('--input_type', type=str, default='feature_uni')
    parser.add_argument('--train_patch_encoder', action='store_true', default=False)
    parser.add_argument('--shuffle_patch', default=False, action='store_true')
    parser.add_argument('--patch_encoder', type=str, default='feature_uni')

    # Loss
    parser.add_argument('--loss', default='CrossEntropyLoss', type=str, choices=LOSSES,
                        help='loss name')
    parser.add_argument('--use_tensorboard', action='store_true', default=False,
                        help="是否使用TensorBoard")
    # Save
    parser.add_argument('--base_save_dir', type=str, default='../results')
    parser.add_argument('--save_atten', action='store_true', default=False)
    parser.add_argument('--save_dir', type=str, default=None,
                        help="specify the save directory to save experiment results, default None."
                             "If not specify, the directory will be create by function create_save_dir(args)")
    parser.add_argument('--save_dir_flag', type=str, default=None,
                        help="append a `string` to the end of save_dir")
    parser.add_argument('--exist_ok', action='store_true', default=False)
    parser.add_argument('--save_model', action='store_true', default=False)
    # Global
    parser.add_argument('--device', default='0',
                        help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--just_test', type=bool, default=False)
    parser.add_argument('--Continue', action='store_true', default=False)
    args = parser.parse_args()

    run(args)


if __name__ == '__main__':
    # Pandas print setting
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    torch.set_num_threads(1)

    # Global variables
    MODELS = ['HGAT', 'CLAM_SB', 'DSMIL', 'TransMIL', 'ABMIL', 'RRTMIL', 'SlideGraph+', 'HGSurvNet', 'Patch_GCN', 'GDFMIL']

    LOSSES = ['CrossEntropyLoss', 'nll_surv', 'Cox_Loss']

    TRAIN = {
        'HGAT': train_HGAT,
        'CLAM_SB': train_CLAM,
        'DSMIL': train_DSMIL,
        'TransMIL': train_TransMIL,
        'ABMIL': train_ABMIL,
        'RRTMIL': train_RRTMIL,
        'SlideGraph+': train_SlideGraph,
        'Patch_GCN': train_Patch_GCN,
        'HGSurvNet': train_HGSurvNet,
        'GDFMIL': train_GDFMIL,
    }
    TEST = {
        'HGAT': test_HGAT,
        'CLAM_SB': test_CLAM,
        'DSMIL': test_DSMIL,
        'TransMIL': test_TransMIL,
        'ABMIL': test_ABMIL,
        'RRTMIL': test_RRTMIL,
        'Patch_GCN': test_Patch_GCN,
        'SlideGraph+': test_SlideGraph,
        'HGSurvNet': test_HGSurvNet,
        'GDFMIL': test_GDFMIL,
    }

    main()
