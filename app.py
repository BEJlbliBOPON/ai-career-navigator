import base64
import json
import pandas as pd
import streamlit as st
from src.core import CATEGORIES, DATA, F, GROUPS, ROOT, schema
from src.predict import predict

st.set_page_config(
    page_title="AI Career Navigator · Навигатор возможностей ИИ",
    page_icon="↗",
    layout="centered",
)
st.markdown(
    """<style>
:root{--ink:#172644;--accent:#3746ab}
.stApp{background:#f7f8fc;color:var(--ink)}.block-container{max-width:62rem;padding-top:3rem;padding-bottom:3rem}
.identity{display:flex;align-items:center;gap:.7rem;font:650 .94rem system-ui;letter-spacing:.025em;color:#293d70}
.mark{display:grid;place-items:center;width:34px;height:34px;background:#3746ab;color:white;border-radius:9px;font-size:23px}
.intro{border-bottom:1px solid #c9cfe0;padding:2rem 0 1.5rem;margin-bottom:.5rem}
.intro{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(0,1fr);align-items:center;gap:2rem}.intro img{width:100%;height:auto}.intro h1{font:550 clamp(2.25rem,4.3vw,3.8rem)/1.01 Georgia,serif;letter-spacing:-.043em;color:#182749;max-width:760px;margin:0;padding:0}
.intro p{font-size:1.04rem;line-height:1.6;color:#48556f;max-width:590px;margin:1.15rem 0 0}
.result{padding:1.45rem;border-left:4px solid #6459aa;background:#eeedf8;margin:1rem 0}.result h3{margin:0;color:#282f60}
.scale{height:8px;background:#dedff0;position:relative;margin:1rem 0}.scale i{height:100%;display:block;background:#494ea4}.scale b{position:absolute;height:16px;top:-4px;border-left:2px solid #182749}
.small{color:#4d5974;font-size:.88rem}.foot{border-top:1px solid #c9cfe0;padding-top:1rem;font-size:.87rem;line-height:1.55;color:#48556f}
@media(max-width:740px){.intro{display:block}.intro img{display:none}}@media(max-width:600px){.block-container{padding:2.5rem 1rem 2rem}.intro{padding:1.3rem 0}.intro h1{font-size:clamp(1.95rem,9vw,2.4rem)}}
</style>""",
    unsafe_allow_html=True,
)
plot_bytes = (ROOT / "reports/figures/occupation_map.png").read_bytes()
plot_uri = base64.b64encode(plot_bytes).decode("ascii")
st.markdown(
    f'<div class="identity"><span class="mark" aria-hidden="true">↗</span>AI Career Navigator</div><div class="intro"><div><h1>Навигатор возможностей ИИ</h1><p>Выберите профессию или опишите её рабочие задачи, чтобы оценить потенциал ускорения и подобрать направления обучения.</p></div><img src="data:image/png;base64,{plot_uri}" alt="Профессии обучающей выборки по двум шкалам: координация движений и работа с компьютерами. Цвет показывает класс." /></div>',
    unsafe_allow_html=True,
)


@st.cache_data
def examples():
    return (
        pd.read_csv(DATA / "Occupation ID Mapping.csv")
        .merge(pd.read_csv(DATA / "train.csv"), on="id", validate="one_to_one")
        .sort_values("профессия")
        .set_index("id")
    )


data = examples()
spec = schema()
mode = st.radio(
    "Способ оценки", ["Пример профессии", "Свои характеристики"], horizontal=True
)
if mode == "Пример профессии":
    choice = st.selectbox(
        "Профессия", data.index, format_func=lambda i: data.loc[i, "профессия"]
    )
    frame = data.loc[[choice], F]
    st.caption(
        "Пример из обучающей выборки. Для независимой оценки качества см. результаты перекрёстной проверки в ноутбуке."
    )
    with st.expander("Посмотреть характеристики профессии"):
        for key, label in [
            ("f48", "Работа с компьютерами"),
            ("f09", "Координация движений"),
            ("f38", "Обслуживание оборудования"),
        ]:
            value = frame[key].iloc[0]
            if pd.notna(value):
                st.progress(
                    (float(value) - 1) / 4, text=f"{label} · {value:.2f} по шкале 1–5"
                )
            else:
                st.caption(f"{label} · нет данных")
        st.dataframe(
            pd.DataFrame(
                {
                    "Характеристика": [spec[k]["description"] for k in F],
                    "Значение": frame.iloc[0].to_list(),
                }
            ),
            hide_index=True,
        )
else:
    st.write(
        "Вводите показатели профессии в целом. Проценты отражают долю опрошенных работников. Оценка по индивидуальным ответам ориентировочная."
    )
    values = {}
    for group, indices in GROUPS.items():
        with st.expander(group, expanded=group == "Опыт и образование"):
            for i in indices:
                key = f"f{i:02}"
                s = spec[key]
                if key == "f49":
                    values[key] = st.selectbox(
                        "Основной тип интересов",
                        range(7),
                        index=None,
                        format_func=lambda n: CATEGORIES[n],
                        placeholder="Нет данных",
                    )
                else:
                    values[key] = st.number_input(
                        s["description"],
                        min_value=float(s["low"]),
                        max_value=float(s["high"]),
                        value=None,
                        step=0.1,
                        key=key,
                        placeholder=f"От {s['low']} до {s['high']}",
                    )
    frame = pd.DataFrame([values], columns=F)
    st.caption(f"Заполнено {frame.notna().sum(axis=1).iloc[0]} из 50 характеристик.")
if st.button("Рассчитать оценку", type="primary"):
    known = int(frame.notna().sum(axis=1).iloc[0])
    if known == 0:
        st.warning("Укажите хотя бы одну характеристику, чтобы получить оценку.")
    else:
        if known < 35:
            st.warning(
                f"Доступно только {known} из 50 характеристик. Оценка особенно неопределённа."
            )
        probs, labels = predict(frame)
        p = float(probs[0])
        label = int(labels[0])
        threshold = json.loads(
            (ROOT / "artifacts/model_config.json").read_text(encoding="utf-8")
        )["threshold"]
        title = (
            "Высокий" if label else "Более ограниченный"
        ) + " потенциал ускорения рабочих задач с помощью ИИ"
        st.markdown(
            f'<section class="result"><p class="small">Результат · класс {label}</p><h3>{title}</h3><div class="scale"><i style="width:{100 * p:.2f}%"></i><b style="left:{100 * threshold:.2f}%"></b></div><p>Вероятность класса 1 по модели: <strong>{p:.1%}</strong> · порог {threshold:.0%}</p></section>',
            unsafe_allow_html=True,
        )
        st.write(
            "Класс 1 соответствует профессиям, где ИИ потенциально ускоряет не менее половины рабочих задач с учётом их весов. Процент на шкале — приближённая оценка вероятности класса 1 для профиля профессии."
        )
        st.subheader("Три направления поддержки")
        row = frame.iloc[0]
        task = (
            "черновик технического регламента"
            if pd.notna(row.f38) and row.f38 >= 2.5
            else "черновик пояснения для коллег"
            if pd.notna(row.f05) and row.f05 >= 3
            else "черновик инструкции к типовой задаче"
        )
        st.markdown(
            f"1. **Освоить инструмент.** Подготовьте с помощью ИИ {task} на учебном примере без служебных данных.\n2. **Отработать экспертную проверку.** Вместе с наставником сверьте каждый шаг черновика с рабочим стандартом и исправьте ошибки.\n3. **Провести пилот.** Выберите одну повторяющуюся задачу, выделите время на обучение и сравните время выполнения и число исправлений до и после пилота."
        )
st.markdown(
    '<p class="foot">Результат модели носит информационный характер и отражает оценку потенциала ускорения рабочих задач. Он не предназначен для принятия решений об увольнении, найме, оплате труда или оценке конкретного сотрудника.</p>',
    unsafe_allow_html=True,
)


