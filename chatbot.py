import os, threading
import gradio as gr
import torch
from PIL import Image
CHAT_ID="Qwen/Qwen2.5-0.5B-Instruct"
IMAGE_ID="segmind/tiny-sd"
chat_lock=threading.Lock(); image_lock=threading.Lock(); chat_model=None; chat_tokenizer=None; image_pipe=None
def get_chat():
    global chat_model,chat_tokenizer
    if chat_model is None:
        from transformers import AutoTokenizer,AutoModelForCausalLM
        chat_tokenizer=AutoTokenizer.from_pretrained(CHAT_ID)
        chat_model=AutoModelForCausalLM.from_pretrained(CHAT_ID,dtype=torch.float32,low_cpu_mem_usage=True)
        chat_model.eval()
    return chat_model,chat_tokenizer
def reply(message,history):
    if not message.strip(): return "Please enter a message."
    try:
        with chat_lock:
            model,tok=get_chat(); messages=[{"role":"system","content":"You are a helpful, friendly assistant. Keep answers clear and concise."}]
            for turn in (history or [])[-8:]:
                if isinstance(turn,dict) and turn.get("role") in ("user","assistant"): messages.append({"role":turn["role"],"content":str(turn.get("content",""))})
                elif isinstance(turn,(list,tuple)) and len(turn)>=2: messages.extend([{"role":"user","content":str(turn[0])},{"role":"assistant","content":str(turn[1])}])
            messages.append({"role":"user","content":message}); inputs=tok.apply_chat_template(messages,add_generation_prompt=True,return_dict=True,return_tensors="pt")
            with torch.inference_mode(): output=model.generate(**inputs,max_new_tokens=256,do_sample=True,temperature=.7,top_p=.9,pad_token_id=tok.eos_token_id)
            return tok.decode(output[0][inputs["input_ids"].shape[-1]:],skip_special_tokens=True).strip() or "Try rephrasing that."
    except Exception as e:
        import traceback; traceback.print_exc(); return f"Chat model error: {type(e).__name__}: {e!r}"
def get_image_pipe():
    global image_pipe
    if image_pipe is None:
        from diffusers import DiffusionPipeline
        image_pipe=DiffusionPipeline.from_pretrained(IMAGE_ID,dtype=torch.float16,safety_checker=None,requires_safety_checker=False)
        image_pipe.enable_attention_slicing(); image_pipe.enable_model_cpu_offload()
    return image_pipe
def make_image(prompt,progress=gr.Progress()):
    if not prompt.strip(): raise gr.Error("Describe the image you want first.")
    try:
        with image_lock:
            progress(.1,desc="Loading image model (download on first use)"); result=get_image_pipe()(prompt=prompt.strip(),num_inference_steps=5,guidance_scale=7.5,height=512,width=512).images[0]
            progress(.8,desc="Upscaling to 1280 x 720"); w,h=result.size
            if w/h>16/9:
                nw=int(h*16/9); left=(w-nw)//2; result=result.crop((left,0,left+nw,h))
            else:
                nh=int(w/(16/9)); top=(h-nh)//2; result=result.crop((0,top,w,top+nh))
            result=result.resize((1280,720),Image.Resampling.LANCZOS); os.makedirs("generated",exist_ok=True); path="generated/image_720p.png"; result.save(path); progress(1,desc="Done"); return result,path
    except Exception as e: raise gr.Error(f"Image generation failed: {e}")
with gr.Blocks(title="Pocket AI") as demo:
    gr.Markdown("# Pocket AI — Local Chat and Image Generation")
    with gr.Tab("Chat"):
        chat=gr.ChatInterface(fn=reply,title="Chat with Pocket AI",examples=["Explain how a neural network learns.","Give me three ideas for a weekend project."])
    with gr.Tab("Create an image"):
        prompt=gr.Textbox(label="Describe your image",placeholder="A tiny cabin under northern lights, illustrated storybook style",lines=3); button=gr.Button("Generate 720p image",variant="primary"); image=gr.Image(label="Generated image",type="pil"); file=gr.File(label="Download 1280 x 720 PNG"); button.click(fn=make_image,inputs=prompt,outputs=[image,file])
    gr.Markdown("Output is 1280 x 720 pixels, upscaled from compact generation for compatibility with 4 GB VRAM. Upscaling adds pixels, not native fine detail.")
if __name__=="__main__": demo.queue().launch(server_name=os.environ.get("POCKET_AI_HOST","127.0.0.1"),server_port=7860,share=False,theme=gr.themes.Soft())
