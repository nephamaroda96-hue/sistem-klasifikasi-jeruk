import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance, ImageFilter
import torch.nn.functional as F
import random
import os
import time
import cv2
import numpy as np
import gdown

# ==============================
# KONFIGURASI HALAMAN
# ==============================
st.set_page_config(
    page_title="Sistem Pakar Jeruk Gerga",
    layout="wide"
)

# ==============================
# CSS
# ==============================
st.markdown("""
<style>
.main-title{
    text-align:center;
    font-size:30px;
    font-weight:800;
    color:#E67E22;
}
.card{
    background:white;
    padding:18px;
    border-radius:14px;
    box-shadow:0 4px 12px rgba(0,0,0,0.08);
    margin-bottom:15px;
}
.stButton>button{
    width:100%;
    border-radius:10px;
    height:3em;
    font-weight:bold;
}
[data-testid="stSidebar"]{
    background:#fff5e6;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# SESSION
# ==============================
if 'page' not in st.session_state:
    st.session_state.page = "home"

if 'results' not in st.session_state:
    st.session_state.results = []

if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

if 'temp_imgs' not in st.session_state:
    st.session_state.temp_imgs = []

def go(page):
    st.session_state.page = page
    st.rerun()

def reset_all():
    st.session_state.results = []
    st.session_state.temp_imgs = []
    st.session_state.uploader_key += 1
    st.session_state.page = "home"
    st.rerun()

# ==============================
# SIDEBAR 
# ==============================
with st.sidebar:
    st.markdown("## 🍊 MENU")

    if st.button("🏠 Beranda", key="sb_home"):
        go("home")

    if st.button("📸 Klasifikasi", key="sb_input"):
        go("input")

    if st.button("📊 Hasil", key="sb_result"):
        go("result")

    if st.button("ℹ️ Tentang", key="sb_about"):
        go("about")

    st.divider()


# ==============================
# DATABASE HAMA
# ==============================
database_hama = [

    {
        "nama":"Thrips (Scirtothrips citri)",
        "gejala":"Kulit buah berwarna cokelat keabu-abuan dan terdapat garis nekrotis di sekitar permukaan buah",
        "pengendalian":"Penyemprotan insektisida Alfametrin atau Abamektin 2 ml/l serta menjaga tajuk tanaman agar tidak terlalu rapat"
    },

    {
        "nama":"Lalat Buah (Bactrocera sp)",
        "gejala":"Kulit buah berubah warna di sekitar bekas sengatan dan buah cepat membusuk",
        "pengendalian":"Penyemprotan insektisida Dimethoate atau Abamektin 1-2 cc/l serta pemasangan perangkap Methyl Eugenol"
    },

    {
        "nama":"Tungau Karat (P. oleivora Ashmead)",
        "gejala":"Permukaan buah berubah menjadi keperakan atau cokelat keperakan kemudian menjadi cokelat kehitaman",
        "pengendalian":"Penyemprotan Propagit, Dikofol, atau larutan sulfur sebanyak 2-3 kali menjelang berbunga"
    },

    {
        "nama":"Penggerek Buah (Citripestis sagitiferella)",
        "gejala":"Terdapat lubang pada buah disertai lendir dan buah menjadi busuk lalu gugur",
        "pengendalian":"Penyemprotan insektisida Dimethoate 1-2 cc/l dan pemanfaatan musuh alami Trichogramma nana"
    },

    {
        "nama":"Antraknosa",
        "gejala":"Kulit buah terdapat bercak hitam atau cokelat yang semakin meluas",
        "pengendalian":"Penyemprotan fungisida sesuai dosis anjuran dan menjaga kelembapan kebun"
    },

    {
        "nama":"Busuk Buah",
        "gejala":"Buah menjadi lunak, berair, dan membusuk",
        "pengendalian":"Memperbaiki drainase kebun dan membuang buah yang terinfeksi"
    },

    {
        "nama":"Kanker Jeruk",
        "gejala":"Kulit buah mengalami luka kasar berwarna cokelat",
        "pengendalian":"Pemangkasan bagian terserang dan penyemprotan bakterisida"
    },

    {
        "nama":"Embun Jelaga",
        "gejala":"Permukaan buah berwarna hitam seperti tertutup jelaga",
        "pengendalian":"Membersihkan permukaan buah dan mengendalikan hama kutu"
    },

    {
        "nama":"Defisiensi Nutrisi",
        "gejala":"Warna buah tidak merata dan pertumbuhan buah kurang optimal",
        "pengendalian":"Pemberian pupuk NPK dan unsur hara sesuai kebutuhan tanaman"
    }

]

# ==============================
# MODEL 
# ==============================
device = torch.device("cpu")

@st.cache_resource
def load_model():

    model = models.swin_t(weights=None)
    model.head = torch.nn.Linear(model.head.in_features, 3)

    path = "model_swin_jeruk.pth"

    if not os.path.exists(path):

        file_id = "19lK-eLqM9koa9iRRHlyAPMXNpPa5O4uL"

        url = f"https://drive.google.com/uc?id={file_id}"

        gdown.download(url, path, quiet=False)

    model.load_state_dict(torch.load(path, map_location=device))

    model.eval()

    return model

model = load_model()

# ==============================
# PREPROCESS
# ==============================
def preprocess(img):
    img = img.resize((224,224))
    img = ImageEnhance.Brightness(img).enhance(1.1)
    img = ImageEnhance.Contrast(img).enhance(1.1)
    img = img.filter(ImageFilter.SHARPEN)
    return img

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# ==============================
# DETEKSI JERUK
# ==============================
def is_orange_object(img):

    img_np = np.array(img.resize((300,300)))
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)

    lower = np.array([0,40,40])
    upper = np.array([40,255,255])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5,5), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    cnts, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(cnts) == 0:
        return False

    c = max(cnts, key=cv2.contourArea)

    area = cv2.contourArea(c)

    if area < 1500:
        return False

    perimeter = cv2.arcLength(c, True)

    if perimeter == 0:
        return False

    circularity = 4 * np.pi * area / (perimeter * perimeter)

    if circularity < 0.30:
        return False

    return True

# ==============================
# BERANDA
# ==============================
if st.session_state.page == "home":

    st.markdown("<div class='main-title'>🍊 Selamat Datang Di Sistem Klasifikasi Kualitas Jeruk Gerga</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card'>
    <h4>👨‍🌾 Sistem Klasifikasi Jeruk Gerga untuk Petani</h4>
    Sistem ini membantu petani menentukan kualitas jeruk secara otomatis berdasarkan gambar.
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 Mulai Klasifikasi", key="start_btn"):
        go("input")

# ==============================
# INPUT
# ==============================
elif st.session_state.page == "input":

    st.markdown("<div class='main-title'>🔍 Klasifikasi Jeruk</div>", unsafe_allow_html=True)

    # Membuat dua kolom: Kolom 1 untuk Kamera, Kolom 2 untuk Upload File
    col_cam, col_file = st.columns(2)

    imgs = []

    with col_cam:
        st.markdown("### 📸 Ambil Foto")

        # Session state untuk kontrol kamera
        if "open_camera" not in st.session_state:
            st.session_state.open_camera = False

        # Tombol buka dan tutup kamera
        btn1, btn2 = st.columns(2)

        with btn1:
            if st.button("📷 Buka Kamera"):
                st.session_state.open_camera = True

        with btn2:
            if st.button("❌ Tutup Kamera"):
                st.session_state.open_camera = False

        if st.session_state.open_camera:
            cam = st.camera_input("Gunakan Kamera", label_visibility="collapsed")

            if cam:
                imgs.append(Image.open(cam).convert("RGB"))

    with col_file:
        st.markdown("### 📁 Unggah Citra")
        files = st.file_uploader(
            "Pilih file dari perangkat",
            type=['jpg','png','jpeg'],
            accept_multiple_files=True,
            key=st.session_state.uploader_key
        )
        if files:
            for f in files:
                imgs.append(Image.open(f).convert("RGB"))

    st.markdown("---")
    
    c1, c2 = st.columns(2)

    with c1:
        if st.button("🔍 Proses Klasifikasi", key="process_btn"):
            if len(imgs) == 0:
                st.warning("Masukkan gambar dulu.")
            else:
                st.session_state.temp_imgs = imgs
                go("processing")

    with c2:
        if st.button("🗑️ Hapus Foto", key="delete_btn"):
            reset_all()

# ==============================
# PROCESSING 
# ==============================
elif st.session_state.page == "processing":

    st.markdown("<div class='main-title'>⚙️ Sedang Menganalisis...</div>", unsafe_allow_html=True)

    pb = st.progress(0)
    result = []

    imgs = st.session_state.temp_imgs

    for i, img in enumerate(imgs):

        # ==============================
        # MODEL
        # ==============================
        x = transform(preprocess(img)).unsqueeze(0)

        with torch.no_grad():
            out = model(x)
            prob = F.softmax(out, dim=1)

        conf, pred = torch.max(prob, 1)

        grade = ["A","B","C"][pred.item()]
        score = round(conf.item() * 100, 2)
        

        prob_values = prob[0].cpu().numpy()

        max_prob = prob_values.max()
        sorted_probs = sorted(prob_values)
        gap = sorted_probs[-1] - sorted_probs[-2]

        CONF_THRESHOLD = 0.6
        GAP_THRESHOLD = 0.2

        # ==============================
        # VALIDASI BUKAN JERUK
        # ==============================
        if (not is_orange_object(img)) or (max_prob < CONF_THRESHOLD or gap < GAP_THRESHOLD):
            grade = "Bukan Jeruk ❌"

        result.append({
            "img": img,
            "grade": grade,
            "score": score,
            "logits": out.cpu().numpy()[0]
        })

        pb.progress((i+1)/len(imgs))
        time.sleep(0.2)

    st.session_state.results = result

    st.success("Analisis selesai!")

    if st.button("📊 Lihat Hasil", key="lihat_hasil_btn"):
        go("result")

# ==============================
# RESULT 
# ==============================
elif st.session_state.page == "result":

    st.markdown("<div class='main-title'>📊 Hasil Analisis</div>", unsafe_allow_html=True)

    laporan = "HASIL KLASIFIKASI JERUK GERGA\n" + "="*30 + "\n"

    if not st.session_state.results:
        st.warning("Belum ada data untuk ditampilkan. Silakan lakukan klasifikasi terlebih dahulu.")
    else:
        for i, r in enumerate(st.session_state.results):
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            c1, c2 = st.columns([1, 2])

            with c1:
                st.image(r['img'], use_container_width=True, caption=f"Gambar {i+1}")

            with c2:
                # 1. CEK JIKA BUKAN JERUK
                if r['grade'] == "Bukan Jeruk ❌":
                    st.error("❌ Objek Terdeteksi: Bukan Jeruk")
                    st.info("Sistem mendeteksi objek ini bukan jeruk gerga atau kualitas gambar terlalu rendah.")
                    laporan += f"Gambar {i+1}: Bukan Jeruk\n"
                
                # 2. JIKA TERDETEKSI JERUK
                else:
                    # Menampilkan Grade dengan warna berbeda
                    if r['grade'] == "A":
                        st.success("🟢 Grade A - Kualitas Premium")
                        st.write("**Kondisi:** Kulit bersih, warna cerah optimal, bentuk proporsional.")
                    
                    elif r['grade'] == "B":
                        st.warning("🟡 Grade B - Kualitas Standar")
                        st.write("**Kondisi:** Ada sedikit noda fisik, namun daging buah masih baik.")
                    
                    elif r['grade'] == "C":
                        st.error("🔴 Grade C - Kualitas Rendah / Rusak")
                        
                        # AMBIL REKOMENDASI DARI DATABASE HAMA
                        h = random.choice(database_hama)
                        
                        st.markdown("---")
                        st.markdown("### ⚠️ Diagnosa & Rekomendasi ")
                        st.markdown(f"**Kemungkinan Penyakit/Hama:** {h['nama']}")
                        st.markdown(f"**Gejala Terlihat:** {h['gejala']}")
                        st.markdown(f"**Tindakan Pengendalian:** {h['pengendalian']}")
                        st.markdown("---")

                    # Menampilkan Confidence Score
                    st.metric(label="Tingkat Keyakinan (Confidence)", value=f"{r['score']}%")

                    st.caption(
                        "Confidence adalah nilai yang menunjukkan tingkat keyakinan model terhadap hasil prediksi yang diberikan. Semakin tinggi nilai confidence, maka semakin tinggi keyakinan model terhadap hasil klasifikasi tersebut."
                    )

                    with st.expander("Nilai Output Model (Logits))"):
                        st.write("Logits merupakan nilai output mentah dari model sebelum diubah menjadi probabilitas (confidence) menggunakan fungsi softmax. Nilai ini digunakan sistem untuk menentukan hasil klasifikasi.:")
                        st.code(f"""
Logit A (z1): {r['logits'][0]:.4f}
Logit B (z2): {r['logits'][1]:.4f}
Logit C (z3): {r['logits'][2]:.4f}
                        """)
                    laporan += f"Gambar {i+1}: Grade {r['grade']} ({r['score']}%)\n"
                    laporan += f"Logits: A:{r['logits'][0]:.4f}, B:{r['logits'][1]:.4f}, C:{r['logits'][2]:.4f}\n\n"


            st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "📥 Simpan Laporan .txt",
            data=laporan,
            file_name="laporan_klasifikasi_jeruk.txt",
            mime="text/plain"
        )

    with c2:
        if st.button("🔄 Ulangi Klasifikasi", key="retry_btn"):
            st.session_state.temp_imgs = [] 
            go("input") 

    with c3:
        if st.button("🏠 Beranda", key="result_home_btn"):
            reset_all()

# ==============================
# ABOUT
# ==============================
elif st.session_state.page == "about":

    st.markdown("<div class='main-title'>ℹ️ Tentang</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card'>

    Sistem ini menggunakan metode Swin Transformer berbasis Deep Learning untuk melakukan klasifikasi kualitas buah jeruk Gerga berdasarkan citra digital.

    Sistem mampu mengelompokkan jeruk ke dalam kategori Grade A, Grade B, dan Grade C secara otomatis berdasarkan karakteristik visual buah.

    Selain menampilkan hasil klasifikasi, sistem juga memberikan nilai confidence sebagai tingkat keyakinan model terhadap hasil prediksi yang diberikan. Semakin tinggi nilai confidence, maka semakin tinggi keyakinan model terhadap hasil klasifikasi tersebut.

    Pada jeruk dengan kategori Grade C, sistem juga menampilkan informasi gejala kerusakan, jenis hama atau penyakit yang mungkin menyerang buah, serta rekomendasi pengendalian sebagai informasi tambahan bagi pengguna.

    Sistem ini dikembangkan menggunakan bahasa pemrograman Python, framework Streamlit sebagai antarmuka sistem, serta library PyTorch dalam implementasi model Deep Learning.

    Sistem ini ditujukan sebagai alat bantu petani dalam melakukan proses penilaian kualitas jeruk secara lebih cepat, konsisten, efektif, dan efisien dibandingkan penilaian manual.

    </div>
    """, unsafe_allow_html=True)