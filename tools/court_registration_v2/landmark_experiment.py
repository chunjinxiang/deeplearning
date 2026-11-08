"""Check readiness, smoke-test mechanics, or explicitly train after all gates pass."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import ROOT,read_json,write_json
from courtvision.court_registration_v2.learning import collect,readiness,train,V2Dataset,ROLES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',default='data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json')
    p.add_argument('--report',default='outputs/court_registration_v2/multicourt_pipeline_20261109/learning_preflight.json')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--smoke',action='store_true');mode.add_argument('--train',action='store_true')
    p.add_argument('--output');p.add_argument('--epochs',type=int,default=40)
    args=p.parse_args();registry=read_json(args.registry)
    records,issues=collect(registry);report=dict(**readiness(registry,records),annotation_issues=issues)
    if args.smoke:
        import torch
        from courtvision.landmark_transfer import ResNet18Heatmaps,official_weights_path
        torch.set_num_threads(4)
        dataset=V2Dataset(records)
        model=ResNet18Heatmaps(initialize_pretrained=True).eval()
        with torch.inference_mode():heat,vis=model(torch.zeros(1,3,384,384))
        assert list(heat.shape)==[1,4,192,192] and list(vis.shape)==[1,4]
        assert torch.isfinite(heat).all() and torch.isfinite(vis).all()
        report['mechanical_smoke']=dict(pretrained_weights=str(official_weights_path()),reviewed_samples_loaded=len(dataset),
            heatmap_shape=list(heat.shape),native_coordinate_target_ids=list(ROLES),
            optimizer_steps=0,trained_checkpoint_written=False,test_images_loaded=0,
            note='Blank-input shape check only; not landmark prediction quality or training.')
    if args.train:
        if not args.output:p.error('--output is required for a new experiment')
        if not report['can_train']:
            write_json(args.report,report);print('NOT STARTED: '+'; '.join(report['blockers']));return
        train(registry,ROOT/args.output,epochs=args.epochs)
    write_json(args.report,report)
    print('Training ready:',report['can_train'])
    print('Reviewed coordinate images:',report['train_coordinate_images'],'train,',report['validation_coordinate_images'],'validation')
    for issue in report['blockers']:print('-',issue)


if __name__=='__main__':main()
