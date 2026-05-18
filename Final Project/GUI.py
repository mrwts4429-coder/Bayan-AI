import gradio as gr
import os
import Final as bayan

print("جاري تحميل موديلات الذكاء الاصطناعي... يرجى الانتظار")
bayan.load_models()

def final_process(text):
    if not text or text.strip() == "":
        return "برجاء إدخال نص أولاً", "غير معروف", "0%"
    try:
        label_en, label_ar, confidence = bayan.get_news_type(text)
        summary = bayan.summarize_text(text)
        conf_percent = f"{float(confidence) * 100:.1f}%"
        return summary, str(label_ar), conf_percent
        
    except Exception as e:
        return f"حدث خطأ أثناء المعالجة: {str(e)}", "خطأ", "0%"
logo_path = "Logo.jpeg" 


custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&display=swap');
.gradio-container {
    background-color: #050a14 !important; 
    color: #e2e8f0 !important;
    font-family: 'Cairo', sans-serif !important;
}
#header {text-align: center; padding: 20px; margin-bottom: 20px;}
#header h1 {color: #00f2fe; font-size: 3rem; text-shadow: 0 0 15px rgba(0,242,254,0.4);}
.main-btn {
    background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%) !important;
    border: none !important;
    color: #050a14 !important;
    font-weight: bold !important;
    box-shadow: 0 4px 15px rgba(0, 210, 255, 0.3) !important;
}
.main-btn:hover {transform: scale(1.02); box-shadow: 0 6px 20px rgba(0, 210, 255, 0.5) !important;}
.output-box {background-color: #0f172a !important; border: 1px solid #1e293b !important; border-radius: 12px !important;}
"""

with gr.Blocks(css=custom_css) as demo: 
    
    
    with gr.Column(elem_id="header"):
        if os.path.exists(logo_path):
            gr.Image(logo_path, show_label=False, height=150, width=150, container=False)
        gr.Markdown("# 💠 Bayan AI")
        gr.Markdown("### المنصة الذكية لتصنيف وتلخيص الأخبار العربية")

   
    with gr.Row():
        
        with gr.Column(scale=1):
            gr.Markdown("#### 📥 إدخال البيانات")
            input_text = gr.Textbox(
                label="نص الخبر الأصلي", 
                placeholder="أدخل النص المراد تحليله هنا...", 
                lines=15,
                rtl=True,
                elem_classes="output-box"
            )
            with gr.Row():
                submit_btn = gr.Button("تحليل وتلخيص ⚡", variant="primary", elem_classes="main-btn")
                clear_btn = gr.Button("مسح", variant="secondary")

        
        with gr.Column(scale=1):
            gr.Markdown("#### 📊 نتائج التحليل الذكي")
            with gr.Row():
                output_category = gr.Label(label="فئة الخبر")
                output_conf = gr.Textbox(label="نسبة الثقة", elem_classes="bayan-box")
            
            output_summary = gr.Textbox(
                label="الملخص النهائي", 
                lines=10, 
                rtl=True,
                elem_classes="output-box"
            )
            gr.Markdown("> تم استخدام أحدث نماذج *NLP* لضمان دقة التصنيف وجودة الصياغة.")

    
    submit_btn.click(
        fn=final_process, 
        inputs=input_text, 
        outputs=[output_summary, output_category, output_conf]
    )
    
    clear_btn.click(
        lambda: [None, None, None, None], 
        None, 
        [input_text, output_summary, output_category, output_conf]
    )

if __name__ == "__main__":
    print("جاري تشغيل Bayan AI... يرجى الانتظار ثواني")
    try:
        demo.launch(
            theme=gr.themes.Soft(), 
            share=True
        )
    except Exception as e:
        print(f"حدث خطأ أثناء التشغيل: {e}")




        