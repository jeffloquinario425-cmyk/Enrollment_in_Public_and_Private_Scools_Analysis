    a.metric("MAE", f"{mae:,.2f}")
    b.metric("RMSE", f"{rmse:,.2f}")
    c.metric("R² score", f"{r2:.3f}")

    scatter = pd.DataFrame({
        "Actual": yr_test,
        "Predicted": yr_pred
    })
    st.plotly_chart(
        px.scatter(
            scatter, x="Actual", y="Predicted",
            title="SVR: Predicted vs Actual Enrollment"
        ),
        use_container_width=True
    )

with tab4:
    st.subheader("Upcoming five-year enrollment-level forecast")
    st.caption(
        "Future Year_Code values 10–14 are labeled 2024–2025 through "
        "2028–2029. These are predicted categories, not exact enrollment counts."
    )

    year_map = {
        10: "2024-2025",
        11: "2025-2026",
        12: "2026-2027",
        13: "2027-2028",
        14: "2028-2029"
    }

    available_types = sorted(model_data["Type_Code"].unique())
    available_levels = sorted(model_data["Level_Code"].unique())

    future = pd.DataFrame([
        {
            "Type_Code": school_type,
            "Level_Code": level,
            "Year_Code": str(year_code)
        }
        for year_code in range(10, 15)
        for school_type in available_types
        for level in available_levels
    ])

    future_enc = encoder.transform(
        future[["Type_Code", "Level_Code", "Year_Code"]]
    )
    future_dense = (
        future_enc.toarray()
        if hasattr(future_enc, "toarray")
        else future_enc
    )

    future["Decision Tree Prediction"] = fitted["Decision Tree"].predict(future_dense)
    future["Random Forest Prediction"] = fitted["Random Forest"].predict(future_dense)
    future["Academic Year"] = future["Year_Code"].astype(int).map(year_map)

    shown = future[[
        "Academic Year",
        "Type_Code",
        "Level_Code",
        "Decision Tree Prediction",
        "Random Forest Prediction"
    ]]

    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.download_button(
        "Download five-year predictions",
        data=shown.to_csv(index=False).encode("utf-8"),
        file_name="five_year_enrollment_predictions.csv",
        mime="text/csv"
    )

    model_choice = st.radio(
        "Forecast model",
        ["Decision Tree Prediction", "Random Forest Prediction"],
        horizontal=True
    )

    counts = (
        future.groupby(["Academic Year", model_choice])
        .size()
        .reset_index(name="Number of predictions")
    )

    fig = px.bar(
        counts,
        x="Academic Year",
        y="Number of predictions",
        color=model_choice,
        barmode="group",
        category_orders={
            "Academic Year": list(year_map.values()),
            model_choice: ["Low", "Medium", "High"]
        },
        title=(
            "Five-Year Forecast Distribution — "
            + model_choice.replace(" Prediction", "")
        )
    )
    st.plotly_chart(fig, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Project dashboard based on the uploaded enrollment dataset.")
st.caption(
    "Note: The dataset provides numeric codes but no codebook explaining "
    "the names of school types or education levels. The dashboard displays "
    "the original codes without guessing their meanings."
)
