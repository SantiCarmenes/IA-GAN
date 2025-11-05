from graphviz import Digraph

def graficar_gan_v5():
    dot = Digraph("GAN_v5", format="png")
    dot.attr(rankdir="TB", size="8,12")  # Orientación vertical
    dot.graph_attr.update(dpi="300")  # Aumentar calidad

    # --- Generador ---
    with dot.subgraph(name="cluster_generador") as g:
        g.attr(style="filled", color="lightblue", label="Generador")
        g.node("g_input", "Input\n(LATENT_DIM + TEXT_EMBEDDING_DIM)", shape="ellipse")
        g.node("g_dense", "Dense\n256x8x8, ReLU", shape="box")
        g.node("g_reshape", "Reshape\n(8, 8, 256)", shape="box")

        for i in range(3):
            g.node(f"g_upsample{i+1}", f"UpSampling2D\n(Layer {i+1})", shape="box")
            g.node(f"g_conv{i+1}", f"Conv2D\n{256 // (2 ** i)}, 4x4, Same", shape="box")
            g.node(f"g_batch{i+1}", "BatchNormalization", shape="parallelogram")
            g.node(f"g_relu{i+1}", "LeakyReLU(0.2)", shape="box")

        g.node("g_output", "Conv2D\n3, 3x3, Same", shape="box")
        g.node("g_tanh", "Tanh\nOutput (64x64x3)", shape="ellipse")

        # Conexiones del generador
        g.edges([
            ("g_input", "g_dense"),
            ("g_dense", "g_reshape"),
        ])
        for i in range(3):
            prev = "g_reshape" if i == 0 else f"g_relu{i}"
            g.edges([
                (prev, f"g_upsample{i+1}"),
                (f"g_upsample{i+1}", f"g_conv{i+1}"),
                (f"g_conv{i+1}", f"g_batch{i+1}"),
                (f"g_batch{i+1}", f"g_relu{i+1}")
            ])
        g.edge("g_relu3", "g_output")
        g.edge("g_output", "g_tanh")

    # --- Discriminador ---
    with dot.subgraph(name="cluster_discriminador") as d:
        d.attr(style="filled", color="lightcoral", label="Discriminador")
        d.node("d_input", "Input\n(IMG_SIZE, IMG_SIZE, 3)", shape="ellipse")
        d.node("d_conv1", "Conv2D\n64, 4x4, Strides=2, Same", shape="box")
        d.node("d_relu1", "LeakyReLU(0.2)", shape="parallelogram")

        for i, filters in enumerate([128, 256, 512], start=2):
            d.node(f"d_conv{i}", f"Conv2D\n{filters}, 4x4, Strides=2, Same", shape="box")
            d.node(f"d_batch{i}", "BatchNormalization", shape="parallelogram")
            d.node(f"d_relu{i}", "LeakyReLU(0.2)", shape="parallelogram")

        d.node("d_flatten", "Flatten", shape="box")
        d.node("d_output", "Dense\n1, Sigmoid", shape="ellipse")

        # Conexiones del discriminador
        d.edges([
            ("d_input", "d_conv1"),
            ("d_conv1", "d_relu1"),
        ])
        for i in range(2, 5):
            prev = "d_relu1" if i == 2 else f"d_relu{i-1}"
            d.edges([
                (prev, f"d_conv{i}"),
                (f"d_conv{i}", f"d_batch{i}"),
                (f"d_batch{i}", f"d_relu{i}")
            ])
        d.edge("d_relu4", "d_flatten")
        d.edge("d_flatten", "d_output")

    # --- Conexión entre generador y discriminador ---
    dot.edge("g_tanh", "d_input", label="Imagen Generada", color="black")

    # Renderizar el gráfico
    dot.render("model_v5", cleanup=True)
    print("Diagrama generado: model_v5.png")

graficar_gan_v5()
