import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# =========================
# CONFIGURAÇÃO DA PÁGINA
# =========================
st.set_page_config(
    page_title="Previsão de Churn",
    page_icon="📉",
    layout="wide"
)

# =========================
# CARREGAR MODELO
# =========================
model = joblib.load("models/churn_model.pkl")

# =========================
# FUNÇÕES AUXILIARES
# =========================
def classify_risk(prob):
    if prob < 0.30:
        return "Baixo"
    elif prob < 0.60:
        return "Médio"
    return "Alto"


def yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def format_brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def prepare_batch_input(df_batch, feature_columns):
    df_batch = df_batch.copy()
    df_batch = pd.get_dummies(df_batch, drop_first=True)
    df_batch = df_batch.reindex(columns=feature_columns, fill_value=0)
    return df_batch


def style_risk_table(df):
    def risk_color(val):
        if val == "Alto":
            return "background-color: #5c1f1f; color: white; font-weight: bold;"
        elif val == "Médio":
            return "background-color: #6b5b1e; color: white; font-weight: bold;"
        elif val == "Baixo":
            return "background-color: #1f4d2e; color: white; font-weight: bold;"
        return ""
    return df.style.map(risk_color, subset=["Nível de risco"])


def build_input_dataframe(
    tenure,
    monthly_charges,
    total_charges,
    senior_citizen_bool,
    partner_bool,
    dependents_bool,
    contract,
    internet_service,
    tech_support_bool,
    online_security_bool,
    paperless_billing_bool,
    payment_method,
    feature_columns
):
    senior_citizen = 1 if senior_citizen_bool else 0
    partner = yes_no(partner_bool)
    dependents = yes_no(dependents_bool)
    tech_support = yes_no(tech_support_bool)
    online_security = yes_no(online_security_bool)
    paperless_billing = yes_no(paperless_billing_bool)

    input_data = {col: 0 for col in feature_columns}

    input_data["SeniorCitizen"] = senior_citizen
    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = monthly_charges
    input_data["TotalCharges"] = total_charges

    if partner == "Yes":
        input_data["Partner_Yes"] = 1

    if dependents == "Yes":
        input_data["Dependents_Yes"] = 1

    if internet_service == "Fiber optic":
        input_data["InternetService_Fiber optic"] = 1
    elif internet_service == "No":
        input_data["InternetService_No"] = 1

    if online_security == "Yes":
        input_data["OnlineSecurity_Yes"] = 1

    if tech_support == "Yes":
        input_data["TechSupport_Yes"] = 1

    if paperless_billing == "Yes":
        input_data["PaperlessBilling_Yes"] = 1

    if contract == "One year":
        input_data["Contract_One year"] = 1
    elif contract == "Two year":
        input_data["Contract_Two year"] = 1

    if payment_method == "Credit card (automatic)":
        input_data["PaymentMethod_Credit card (automatic)"] = 1
    elif payment_method == "Electronic check":
        input_data["PaymentMethod_Electronic check"] = 1
    elif payment_method == "Mailed check":
        input_data["PaymentMethod_Mailed check"] = 1

    return pd.DataFrame([input_data])


def run_individual_prediction(
    tenure,
    monthly_charges,
    total_charges,
    senior_citizen_bool,
    partner_bool,
    dependents_bool,
    contract,
    internet_service,
    tech_support_bool,
    online_security_bool,
    paperless_billing_bool,
    payment_method,
    feature_columns
):
    input_df = build_input_dataframe(
        tenure=tenure,
        monthly_charges=monthly_charges,
        total_charges=total_charges,
        senior_citizen_bool=senior_citizen_bool,
        partner_bool=partner_bool,
        dependents_bool=dependents_bool,
        contract=contract,
        internet_service=internet_service,
        tech_support_bool=tech_support_bool,
        online_security_bool=online_security_bool,
        paperless_billing_bool=paperless_billing_bool,
        payment_method=payment_method,
        feature_columns=feature_columns
    )

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    risk_level = classify_risk(probability)

    st.subheader("Resultado da previsão")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric("Probabilidade de churn", f"{probability:.2%}")

    with metric_col2:
        st.metric("Nível de risco", risk_level)

    with metric_col3:
        st.metric("Cobrança acumulada estimada", format_brl(total_charges))

    st.progress(float(probability))

    if risk_level == "Alto":
        st.error("Cliente com alto risco de churn.")
    elif risk_level == "Médio":
        st.warning("Cliente com risco moderado de churn.")
    else:
        st.success("Cliente com baixo risco de churn.")

    st.markdown("### Interpretação")

    insights = []

    if contract == "Month-to-month":
        insights.append("- Contratos mensais costumam apresentar maior risco de churn.")

    if tech_support_bool is False:
        insights.append("- A ausência de suporte técnico está associada a maior cancelamento.")

    if online_security_bool is False:
        insights.append("- Clientes sem segurança online tendem a apresentar maior risco.")

    if monthly_charges > 80:
        insights.append("- Cobranças mensais elevadas podem aumentar a probabilidade de churn.")

    if tenure < 12:
        insights.append("- Clientes recentes costumam apresentar maior chance de cancelamento.")

    if internet_service == "Fiber optic":
        insights.append("- Clientes com internet fibra ótica podem apresentar maior risco em comparação a outros perfis.")

    if not insights:
        insights.append("- O perfil informado não apresenta sinais fortes de risco entre os principais drivers analisados.")

    for insight in insights:
        st.write(insight)

    with st.expander("Ver dados processados da previsão"):
        st.dataframe(input_df, use_container_width=True)


# =========================
# SIDEBAR
# =========================
st.sidebar.subheader("Ações rápidas")
fill_example = st.sidebar.button("Preencher exemplo de alto risco")

# =========================
# TÍTULO
# =========================
st.title("📉 Previsão de Churn de Clientes")
st.markdown(
    """
    Sistema interativo para estimar a probabilidade de cancelamento de clientes,
    com foco em **retenção**, **priorização de risco** e **apoio à tomada de decisão**.
    """
)

# =========================
# FEATURES DO MODELO
# =========================
feature_columns = [
    'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
    'gender_Male', 'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes',
    'MultipleLines_No phone service', 'MultipleLines_Yes',
    'InternetService_Fiber optic', 'InternetService_No',
    'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
    'OnlineBackup_No internet service', 'OnlineBackup_Yes',
    'DeviceProtection_No internet service', 'DeviceProtection_Yes',
    'TechSupport_No internet service', 'TechSupport_Yes',
    'StreamingTV_No internet service', 'StreamingTV_Yes',
    'StreamingMovies_No internet service', 'StreamingMovies_Yes',
    'Contract_One year', 'Contract_Two year',
    'PaperlessBilling_Yes',
    'PaymentMethod_Credit card (automatic)',
    'PaymentMethod_Electronic check',
    'PaymentMethod_Mailed check'
]

# =========================
# ESTADO INICIAL / EXEMPLO
# =========================
if "form_defaults" not in st.session_state:
    st.session_state.form_defaults = {
        "tenure": 12,
        "monthly_charges": 70.0,
        "senior_citizen_bool": False,
        "partner_bool": True,
        "dependents_bool": True,
        "contract_label": "Mensal",
        "internet_service_label": "DSL",
        "tech_support_bool": True,
        "online_security_bool": True,
        "paperless_billing_bool": True,
        "payment_label": "Cheque eletrônico"
    }

if fill_example:
    st.session_state.form_defaults = {
        "tenure": 4,
        "monthly_charges": 95.0,
        "senior_citizen_bool": True,
        "partner_bool": False,
        "dependents_bool": False,
        "contract_label": "Mensal",
        "internet_service_label": "Fibra óptica",
        "tech_support_bool": False,
        "online_security_bool": False,
        "paperless_billing_bool": True,
        "payment_label": "Cheque eletrônico"
    }

defaults = st.session_state.form_defaults

contract_map = {
    "Mensal": "Month-to-month",
    "Anual": "One year",
    "Dois anos": "Two year"
}

internet_map = {
    "DSL": "DSL",
    "Fibra óptica": "Fiber optic",
    "Sem internet": "No"
}

payment_map = {
    "Cheque eletrônico": "Electronic check",
    "Cheque enviado por correio": "Mailed check",
    "Transferência bancária automática": "Bank transfer (automatic)",
    "Cartão de crédito automático": "Credit card (automatic)"
}

# =========================
# ABAS
# =========================
tab1, tab2, tab3 = st.tabs(["🔍 Previsão individual", "📂 Previsão em lote", "ℹ️ Sobre o projeto"])

# =========================
# ABA 1 - PREVISÃO INDIVIDUAL
# =========================
with tab1:
    st.header("🔍 Previsão individual")
    st.caption("Preencha os dados do cliente para estimar o risco de churn.")

    with st.form("individual_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Perfil do cliente")

            tenure = st.slider(
                "Tempo como cliente (meses)",
                min_value=1,
                max_value=72,
                value=defaults["tenure"],
                help="Número de meses em que o cliente está ativo na empresa."
            )

            monthly_charges = st.number_input(
                "Cobrança mensal (R$)",
                min_value=0.0,
                value=float(defaults["monthly_charges"]),
                step=1.0,
                help="Valor mensal cobrado do cliente."
            )

            total_charges = round(tenure * monthly_charges, 2)
            st.metric(
                "Cobrança total acumulada estimada (R$)",
                format_brl(total_charges)
            )

            senior_citizen_bool = st.checkbox(
                "Cliente é idoso?",
                value=defaults["senior_citizen_bool"]
            )

            partner_bool = st.checkbox(
                "Possui parceiro(a)?",
                value=defaults["partner_bool"]
            )

            dependents_bool = st.checkbox(
                "Possui dependentes?",
                value=defaults["dependents_bool"]
            )

        with col2:
            st.markdown("#### Contrato e serviços")

            contract_label = st.radio(
                "Tipo de contrato",
                options=list(contract_map.keys()),
                horizontal=True,
                index=list(contract_map.keys()).index(defaults["contract_label"])
            )
            contract = contract_map[contract_label]

            internet_service_label = st.selectbox(
                "Serviço de internet",
                options=list(internet_map.keys()),
                index=list(internet_map.keys()).index(defaults["internet_service_label"])
            )
            internet_service = internet_map[internet_service_label]

            tech_support_bool = st.checkbox(
                "Possui suporte técnico?",
                value=defaults["tech_support_bool"]
            )

            online_security_bool = st.checkbox(
                "Possui segurança online?",
                value=defaults["online_security_bool"]
            )

            paperless_billing_bool = st.checkbox(
                "Recebe fatura digital?",
                value=defaults["paperless_billing_bool"]
            )

            payment_label = st.selectbox(
                "Método de pagamento",
                options=list(payment_map.keys()),
                index=list(payment_map.keys()).index(defaults["payment_label"])
            )
            payment_method = payment_map[payment_label]

        c1, c2 = st.columns([1, 4])
        with c1:
            submit_individual = st.form_submit_button("Prever churn")

    if submit_individual:
        run_individual_prediction(
            tenure=tenure,
            monthly_charges=monthly_charges,
            total_charges=total_charges,
            senior_citizen_bool=senior_citizen_bool,
            partner_bool=partner_bool,
            dependents_bool=dependents_bool,
            contract=contract,
            internet_service=internet_service,
            tech_support_bool=tech_support_bool,
            online_security_bool=online_security_bool,
            paperless_billing_bool=paperless_billing_bool,
            payment_method=payment_method,
            feature_columns=feature_columns
        )

# =========================
# ABA 2 - PREVISÃO EM LOTE
# =========================
with tab2:
    st.header("📂 Previsão em lote via CSV")
    st.write("Faça upload de um arquivo CSV com vários clientes para prever churn em lote.")

    uploaded_file = st.file_uploader("Envie um arquivo CSV", type=["csv"])

    if uploaded_file is not None:
        batch_raw = pd.read_csv(uploaded_file)

        st.subheader("Prévia do arquivo enviado")
        st.dataframe(batch_raw.head(), use_container_width=True)

        if st.button("Processar previsão em lote"):
            try:
                batch_input = prepare_batch_input(batch_raw, feature_columns)

                batch_pred = model.predict(batch_input)
                batch_prob = model.predict_proba(batch_input)[:, 1]

                results = batch_raw.copy()
                results["Previsão churn"] = pd.Series(batch_pred).map({0: "Não", 1: "Sim"})
                results["Probabilidade de churn"] = batch_prob
                results["Nível de risco"] = results["Probabilidade de churn"].apply(classify_risk)

                results = results.sort_values(by="Probabilidade de churn", ascending=False)

                total_clients = len(results)
                high_risk = (results["Nível de risco"] == "Alto").sum()
                medium_risk = (results["Nível de risco"] == "Médio").sum()
                low_risk = (results["Nível de risco"] == "Baixo").sum()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total de clientes", total_clients)
                m2.metric("Alto risco", high_risk)
                m3.metric("Médio risco", medium_risk)
                m4.metric("Baixo risco", low_risk)

                st.subheader("Distribuição de risco de churn")

                risk_counts = results["Nível de risco"].value_counts().reset_index()
                risk_counts.columns = ["Nível de risco", "Quantidade"]

                color_map = {
                    "Alto": "#e74c3c",
                    "Médio": "#f1c40f",
                    "Baixo": "#2ecc71"
                }

                fig = px.pie(
                    risk_counts,
                    names="Nível de risco",
                    values="Quantidade",
                    hole=0.55,
                    color="Nível de risco",
                    color_discrete_map=color_map,
                    title="Distribuição de clientes por nível de risco"
                )

                fig.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Resultado das previsões em lote")

                display_results = results.copy()
                if "Probabilidade de churn" in display_results.columns:
                    display_results["Probabilidade de churn"] = display_results["Probabilidade de churn"].apply(lambda x: f"{x:.2%}")

                st.dataframe(
                    style_risk_table(display_results),
                    use_container_width=True
                )

                st.subheader("Top 10 clientes com maior risco de churn")
                top_risk = results.sort_values(
                    by="Probabilidade de churn",
                    ascending=False
                ).head(10).copy()

                top_risk["Probabilidade de churn"] = top_risk["Probabilidade de churn"].apply(lambda x: f"{x:.2%}")

                st.dataframe(
                    style_risk_table(top_risk),
                    use_container_width=True
                )

                csv_result = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="📥 Baixar resultado em CSV",
                    data=csv_result,
                    file_name="batch_churn_predictions.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Erro ao processar o arquivo: {e}")

# =========================
# ABA 3 - SOBRE O PROJETO
# =========================
with tab3:
    st.header("ℹ️ Sobre o projeto")

    st.markdown(
        """
        Este projeto foi desenvolvido para resolver um problema clássico de negócio:  
        **identificar clientes com maior probabilidade de cancelamento (churn)**.

        Em muitos setores, como telecom, SaaS, bancos, streaming e assinaturas,
        perder clientes impacta diretamente a receita.  
        Como normalmente é mais caro conquistar um novo cliente do que manter um cliente atual,
        prever churn com antecedência ajuda a orientar ações de retenção, campanhas segmentadas e decisões comerciais.
        """
    )

    st.markdown("## 🎯 Objetivo")
    st.markdown(
        """
        O objetivo principal foi construir um sistema capaz de:

        - prever se um cliente apresenta risco de churn;
        - estimar a **probabilidade** de cancelamento;
        - transformar a previsão em uma classificação prática de risco;
        - permitir análise **individual** e também **em lote** via CSV;
        - traduzir os resultados em uma linguagem útil para negócio.
        """
    )

    st.markdown("## 📁 Dataset utilizado")
    st.markdown(
        """
        Foi utilizado o dataset **Telco Customer Churn**, amplamente usado em problemas de classificação de churn.

        O conjunto contém informações de clientes de telecom, incluindo:

        - tempo como cliente (`tenure`);
        - cobrança mensal (`MonthlyCharges`);
        - cobrança total (`TotalCharges`);
        - tipo de contrato;
        - método de pagamento;
        - serviços adicionais como suporte técnico e segurança online;
        - variável alvo `Churn`, indicando se o cliente cancelou ou não.

        Após limpeza, o dataset ficou com aproximadamente:

        - **7.032 registros**
        - **30 features após encoding**
        """
    )

    st.markdown("## 🧹 Etapas de preparação dos dados")
    st.markdown(
        """
        Antes de treinar os modelos, foi necessário preparar os dados.

        ### 1. Inspeção inicial
        Foram analisados:
        - tipos de dados;
        - valores ausentes;
        - estrutura das colunas;
        - distribuição da variável alvo.

        ### 2. Correção de tipos
        A coluna `TotalCharges` veio como texto (`object`) e foi convertida para numérico.

        ### 3. Tratamento de valores ausentes
        Registros inconsistentes foram removidos após conversão segura da coluna `TotalCharges`.

        ### 4. Remoção de coluna irrelevante
        A coluna `customerID` foi removida, pois era apenas identificador e não contribuía para a previsão.

        ### 5. Conversão da target
        A variável `Churn` foi mapeada para:
        - `0` = não churn
        - `1` = churn

        ### 6. Encoding
        Variáveis categóricas foram transformadas em formato numérico com **One-Hot Encoding**,
        permitindo o uso pelos algoritmos de Machine Learning.
        """
    )

    st.markdown("## 📊 Análise exploratória")
    st.markdown(
        """
        Durante a análise exploratória, alguns padrões importantes foram identificados:

        - clientes com **menos tempo de relacionamento** tendem a cancelar mais;
        - contratos **mensais** apresentam churn muito maior do que contratos anuais e bianuais;
        - clientes com **cobrança mensal mais alta** tendem a apresentar maior risco;
        - ausência de **suporte técnico** e **segurança online** aparece associada a churn mais elevado.

        Esses insights foram importantes porque ajudaram a validar o problema de negócio e
        orientar a interpretação posterior dos modelos.
        """
    )

    st.markdown("## 🤖 Modelos testados")
    st.markdown(
        """
        Foram testadas diferentes abordagens para comparar desempenho:

        ### 1. Logistic Regression
        Foi utilizada como **baseline**, por ser:
        - simples;
        - rápida;
        - interpretável;
        - muito usada em problemas de churn.

        ### 2. Logistic Regression com SMOTE
        Como a base apresentava desbalanceamento entre as classes,
        foi aplicada a técnica **SMOTE (Synthetic Minority Over-sampling Technique)** para balancear a classe minoritária.

        Isso foi feito porque, em churn, o que mais importa muitas vezes não é a acurácia geral,
        mas sim a capacidade de detectar clientes que realmente estão em risco.

        ### 3. Random Forest
        Também foi treinado um modelo de Random Forest para comparação,
        buscando avaliar ganhos em robustez, não linearidade e feature importance.
        """
    )

    st.markdown("## ⚖️ Desbalanceamento de classes")
    st.markdown(
        """
        A variável alvo apresentou a seguinte distribuição aproximada:

        - **73,4%** clientes sem churn
        - **26,6%** clientes com churn

        Isso significa que o problema é desbalanceado.

        Sem tratamento, o modelo tende a acertar melhor os clientes estáveis,
        mas pode falhar justamente em detectar os clientes que vão cancelar.

        Por esse motivo, foi aplicada a técnica **SMOTE** no conjunto de treino.
        """
    )

    st.markdown("## 📈 Resultados dos modelos")
    st.markdown(
        """
        Durante os testes, os resultados mais relevantes foram:

        ### Logistic Regression (baseline)
        - **Accuracy:** ~0.79
        - **Recall da classe churn:** ~0.52
        - **Precision da classe churn:** ~0.62

        Interpretação:
        o modelo apresentou bom desempenho geral, mas ainda deixava escapar muitos clientes que realmente dariam churn.

        ### Logistic Regression + SMOTE
        - **Accuracy:** ~0.76
        - **Recall da classe churn:** ~0.67
        - **Precision da classe churn:** ~0.54

        Interpretação:
        houve queda pequena de accuracy, mas aumento importante na capacidade de detectar churn.
        Em cenários de retenção, esse trade-off costuma ser desejável.

        ### Random Forest
        - **Accuracy:** ~0.76
        - **Recall da classe churn:** ~0.57
        - **Precision da classe churn:** ~0.54

        Interpretação:
        o Random Forest ficou competitivo, mas a Logistic Regression com SMOTE
        apresentou melhor sensibilidade para detectar clientes em risco.
        """
    )

    st.markdown("## 🧠 Principais variáveis relevantes")
    st.markdown(
        """
        A análise dos coeficientes e das importâncias das variáveis mostrou que alguns fatores são especialmente relevantes:

        ### Fatores associados a maior churn
        - contrato mensal (`Month-to-month`);
        - internet fibra ótica;
        - pagamento por cheque eletrônico;
        - ausência de suporte técnico;
        - ausência de segurança online;
        - cobrança mensal mais elevada;
        - menor tempo como cliente.

        ### Fatores associados a menor churn
        - contrato de um ou dois anos;
        - suporte técnico;
        - segurança online;
        - clientes com mais tempo de relacionamento;
        - clientes com maior histórico de faturamento total.
        """
    )

    st.markdown("## 🏗️ Como o app foi construído")
    st.markdown(
        """
        O app foi desenvolvido em **Streamlit** para transformar o modelo em um produto interativo.

        Ele possui duas frentes principais:

        ### 1. Previsão individual
        Permite preencher o perfil de um cliente e obter:
        - probabilidade de churn;
        - nível de risco;
        - interpretação textual dos principais sinais de risco.

        ### 2. Previsão em lote
        Permite enviar um arquivo CSV com vários clientes e gerar:
        - previsão por cliente;
        - probabilidade de churn;
        - classificação de risco;
        - gráfico de distribuição;
        - ranking dos clientes mais críticos;
        - download do resultado final.
        """
    )

    st.markdown("## 💼 Valor de negócio do projeto")
    st.markdown(
        """
        Esse projeto não foi pensado apenas como exercício técnico.

        Ele simula um caso real de uso em que uma empresa pode:

        - priorizar clientes com maior risco;
        - orientar campanhas de retenção;
        - reduzir cancelamentos;
        - apoiar áreas de CRM, comercial e customer success;
        - transformar dados em ação prática.

        Ou seja, além da parte analítica, o projeto também demonstra preocupação com
        **aplicação real**, **interpretação** e **entrega de valor**.
        """
    )

    st.markdown("## 🛠️ Stack utilizada")
    st.markdown(
        """
        - **Python**
        - **Pandas**
        - **NumPy**
        - **Scikit-learn**
        - **imbalanced-learn (SMOTE)**
        - **Plotly**
        - **Streamlit**
        - **Joblib**
        """
    )

    st.markdown("## 👀 O que este projeto demonstra")
    st.markdown(
        """
        Para recrutadores e avaliadores técnicos, este projeto evidencia capacidade de:

        - estruturar um problema de negócio como problema de Machine Learning;
        - limpar e preparar dados reais;
        - realizar análise exploratória com interpretação;
        - lidar com desbalanceamento de classes;
        - comparar modelos;
        - interpretar resultados;
        - transformar modelo em aplicação interativa;
        - construir uma solução utilizável por usuários não técnicos.
        """
    )

    st.markdown("## ✅ Resumo final")
    st.markdown(
        """
        Em resumo, este projeto foi desenvolvido para ir além de um notebook de modelagem.

        A proposta foi construir uma solução completa de ponta a ponta, cobrindo:

        - entendimento do problema;
        - tratamento de dados;
        - modelagem;
        - avaliação;
        - interpretação;
        - deploy em Streamlit.

        O resultado é uma aplicação que pode ser usada tanto como **case de portfólio**
        quanto como base para evoluções futuras, como:
        - pipeline profissional com `Pipeline` do scikit-learn;
        - explicabilidade avançada com SHAP;
        - deploy em nuvem;
        - integração com API.
        """
    )