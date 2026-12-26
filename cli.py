import argparse, sys
from pathlib import Path
import torch
from PIL import Image, ImageOps
from train import DigitNet

def prep(path):
    import torchvision.transforms as T
    im=ImageOps.invert(Image.open(path).convert("L")); im.thumbnail((20,20)); canvas=Image.new("L",(28,28)); canvas.paste(im,((28-im.width)//2,(28-im.height)//2)); return T.ToTensor()(canvas).unsqueeze(0)
def main():
    p=argparse.ArgumentParser(prog="digit-ai",description="Handwritten digit recognizer"); p.add_argument("image",nargs="?"); p.add_argument("--model",default="digit_model.pt"); p.add_argument("--top",type=int,default=3); a=p.parse_args()
    if not Path(a.model).exists(): p.error(f"Model not found: {a.model}. Run python train.py first.")
    d=torch.device("cuda" if torch.cuda.is_available() else "cpu"); m=DigitNet().to(d); ck=torch.load(a.model,map_location=d,weights_only=True); m.load_state_dict(ck["state_dict"]); m.eval()
    print("\n  ╭──────────────────────────────╮\n  │       ✦  DIGIT AI  ✦          │\n  ╰──────────────────────────────╯"); print(f"  Device: {d} | Model: {a.model}")
    def predict(path):
        x=prep(path).to(d)
        with torch.no_grad(): probs=torch.softmax(m(x),1)[0]
        vals,ids=probs.topk(max(1,min(a.top,10))); print(f"\n  Image: {path}\n  Prediction: {ids[0].item()} ({vals[0].item():.1%} confidence)")
        for i,v in zip(ids.tolist(),vals.tolist()): print(f"    {i}  {chr(9608)*int(v*24):<24} {v:.1%}")
    if a.image:
        try: predict(a.image)
        except Exception as e: print(f"Could not read image: {e}",file=sys.stderr); raise SystemExit(1)
    else:
        print("\n  Enter an image path, or q to quit.")
        while True:
            try: s=input("\n  digit-ai > ").strip()
            except (EOFError,KeyboardInterrupt): print("\n  Bye!"); break
            if s.lower() in ("q","quit","exit"): print("  Bye!"); break
            if s:
                try: predict(s)
                except Exception as e: print(f"  Could not read image: {e}")
if __name__=="__main__": main()
