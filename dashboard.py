# =====================================================================
# TAB 2: PROCESS MINING (DFG + Process Tree + Metrics)
# =====================================================================
with tab2:
    st.markdown('<h2 class="sub-header">🔄 Business Process Mining & Analysis</h2>', unsafe_allow_html=True)

    st.markdown("""
    Discover, analyze and optimize your DevOps processes using advanced process mining techniques.
    Visualize actual workflows, identify bottlenecks, and detect process deviations.
    """)

    # Préparation des données pour PM4Py
    df_pm = df_filtered.copy()

    # Choix du timestamp : Completion_Date > Due_Date > Start_Date
    if 'Completion_Date' in df_pm.columns and df_pm['Completion_Date'].notna().any():
        df_pm['timestamp'] = pd.to_datetime(df_pm['Completion_Date'], errors='coerce')
    elif 'Due_Date' in df_pm.columns:
        df_pm['timestamp'] = pd.to_datetime(df_pm['Due_Date'], errors='coerce')
    elif 'Start_Date' in df_pm.columns:
        df_pm['timestamp'] = pd.to_datetime(df_pm['Start_Date'], errors='coerce')
    else:
        df_pm['timestamp'] = pd.Timestamp.now() - pd.to_timedelta(range(len(df_pm)), unit='D')

    df_pm = df_pm.dropna(subset=['timestamp'])

    if pd.api.types.is_datetime64tz_dtype(df_pm['timestamp']):
        df_pm['timestamp'] = df_pm['timestamp'].dt.tz_convert(None)

    # Cas = projet
    df_pm['Case_ID'] = df_pm['Project_Name']

    df_pm = df_pm.rename(columns={
        'Case_ID': 'case:concept:name',
        'Task_Name': 'concept:name',
        'timestamp': 'time:timestamp'
    })

    df_pm['lifecycle:transition'] = 'complete'

    # ---- sous-onglets ----
    subtab1, subtab2, subtab3 = st.tabs(["📊 DFG - Process Map", "🌳 Process Tree", "📈 Process Metrics"])

    # -------------------------
    # Subtab 1: DFG
    # -------------------------
    with subtab1:
        st.markdown("### 🗺️ Directly-Follows Graph (Process Map)")
        st.markdown("Interactive visualization of process flows showing the sequence of activities and their frequencies.")

        try:
            dfg, start_activities, end_activities = pm4py.discover_dfg(df_pm)

            if dfg:
                dfg_data = []
                for (source, target), frequency in dfg.items():
                    dfg_data.append({
                        'source': source,
                        'target': target,
                        'frequency': frequency
                    })

                dfg_df = pd.DataFrame(dfg_data)
                total_transitions = dfg_df['frequency'].sum()
                dfg_df['percentage'] = (dfg_df['frequency'] / total_transitions * 100).round(2)

                min_freq_pct = st.slider(
                    "Minimum transition frequency (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=1.0,
                    step=1.0,
                    help="Filter out transitions below this percentage"
                )

                dfg_filtered = dfg_df[dfg_df['percentage'] >= min_freq_pct].copy()

                if not dfg_filtered.empty:
                    col_dfg1, col_dfg2 = st.columns([2, 1])

                    with col_dfg1:
                        try:
                            from pm4py.visualization.dfg import visualizer as dfg_visualizer

                            dfg_filtered_dict = {
                                (row['source'], row['target']): row['frequency']
                                for _, row in dfg_filtered.iterrows()
                            }

                            parameters = {
                                dfg_visualizer.Variants.FREQUENCY.value.Parameters.FORMAT: "png"
                            }

                            gviz = dfg_visualizer.apply(
                                dfg_filtered_dict,
                                parameters=parameters,
                                variant=dfg_visualizer.Variants.FREQUENCY
                            )

                            temp_path = "temp_dfg.png"
                            dfg_visualizer.save(gviz, temp_path)
                            st.image(temp_path, caption="Process Map - Directly Follows Graph", use_container_width=True)

                            if os.path.exists(temp_path):
                                os.remove(temp_path)
                        except Exception as e:
                            st.warning(f"Could not generate DFG visualization: {e}")
                            st.info("Showing tabular representation instead")

                    with col_dfg2:
                        st.markdown("#### 📊 Transition Statistics")
                        st.metric("Total Transitions", len(dfg_df))
                        st.metric("Displayed Transitions", len(dfg_filtered))
                        st.metric("Total Flow", total_transitions)

                        st.markdown("#### 🎯 Most Frequent Paths")
                        top_transitions = dfg_df.nlargest(5, 'frequency')[['source', 'target', 'frequency', 'percentage']]
                        st.dataframe(top_transitions, use_container_width=True)

                st.markdown("### 📋 Detailed Transition Table")
                if 'dfg_filtered' in locals() and not dfg_filtered.empty:
                    display_df = dfg_filtered[['source', 'target', 'frequency', 'percentage']].sort_values('frequency', ascending=False)
                    st.dataframe(display_df, use_container_width=True)
                else:
                    st.info("No transitions above selected threshold.")
            else:
                st.info("No process flows detected in the filtered data")

        except Exception as e:
            st.error(f"Error in DFG analysis: {e}")
            st.info("Make sure your data contains valid task sequences")

    # -------------------------
    # Subtab 2: Process Tree
    # -------------------------
    with subtab2:
        st.markdown("### 🌳 Process Tree Discovery")
        st.markdown("Hierarchical representation of the process structure using Inductive Miner algorithm.")

        if 'Phase' in df_filtered.columns:
            phases = sorted(df_filtered['Phase'].dropna().unique().tolist())
            phase_event_counts = df_pm.groupby('Phase').size().to_dict() if 'Phase' in df_pm.columns else {}

            selected_phase_tree = st.selectbox(
                "Select Phase for Process Tree",
                ['All Phases'] + phases,
                help="Select a phase to analyze. Phases with more tasks produce better results."
            )

            if selected_phase_tree != 'All Phases':
                df_tree = df_pm[df_pm['Phase'] == selected_phase_tree].copy()
            else:
                df_tree = df_pm.copy()

            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("Events Available", len(df_tree))
            with col_info2:
                st.metric("Cases", df_tree['case:concept:name'].nunique() if not df_tree.empty else 0)
            with col_info3:
                st.metric("Activities", df_tree['concept:name'].nunique() if not df_tree.empty else 0)

            if not df_tree.empty and len(df_tree) >= 4:
                try:
                    from pm4py.objects.conversion.log import converter as log_converter
                    from pm4py.algo.discovery.inductive import algorithm as inductive_miner
                    from pm4py.visualization.process_tree import visualizer as pt_visualizer

                    event_log = log_converter.apply(
                        df_tree,
                        variant=log_converter.Variants.TO_EVENT_LOG
                    )

                    tree = inductive_miner.apply(event_log)

                    gviz = pt_visualizer.apply(tree)
                    tree_path = "temp_process_tree.png"
                    pt_visualizer.save(gviz, tree_path)

                    col_tree1, col_tree2 = st.columns([3, 1])

                    with col_tree1:
                        st.image(tree_path, caption=f"Process Tree - {selected_phase_tree}", use_container_width=True)

                    with col_tree2:
                        st.markdown("#### 📊 Tree Statistics")
                        st.metric("Cases", df_tree['case:concept:name'].nunique())
                        st.metric("Activities", df_tree['concept:name'].nunique())
                        st.metric("Events", len(df_tree))

                        st.markdown("""
                        **Legend:**
                        - **→** Sequence  
                        - **×** Parallel  
                        - **+** Choice  
                        - **⟲** Loop  
                        """)

                    if os.path.exists(tree_path):
                        os.remove(tree_path)

                except Exception as e:
                    st.error(f"Error generating process tree: {e}")
            else:
                st.warning(f"""
                ⚠️ **Insufficient Data for Process Tree Generation**
                - Current events: **{len(df_tree)}**
                - Required minimum: **4 events**
                """)

                st.info("""
                💡 **Suggestions:**
                - Select **'All Phases'** for a complete view
                - Choose a phase with more tasks
                - Adjust your filters in the sidebar to include more data
                """)

                if phase_event_counts:
                    st.markdown("#### 📊 Events per Phase:")
                    for phase, count in sorted(phase_event_counts.items(), key=lambda x: x[1], reverse=True):
                        status_icon = "✅" if count >= 4 else "❌"
                        st.markdown(f"{status_icon} **{phase}**: {count} events")
        else:
            st.info("Phase column not available for process tree analysis")

    # -------------------------
    # Subtab 3: Metrics
    # -------------------------
    with subtab3:
        st.markdown("### 📈 Process Performance Metrics")
        # (garde ici ton code des métriques de variantes/compliance, etc.)
