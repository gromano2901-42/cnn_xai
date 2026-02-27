import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
import shap
import matplotlib.gridspec as gridspec
from skimage.segmentation import slic
from skimage.color import gray2rgb
from sklearn.metrics import pairwise_distances
from skimage.transform import resize
from scipy.stats import spearmanr
import warnings
from math import pi


def cam(img, model):
    """
    Parameters
    ----------
    img : np.array (H, W, C) o (H, W)
    model : modello Keras/TensorFlow con predict()

    Returns
    -------
    heatmap : importanza per pixel

    """
    last_conv_layer_name = [layer.name for layer in model.layers if 'conv' in layer.name][-1]
    last_conv_layer = model.get_layer(last_conv_layer_name)
    _ = model(tf.keras.Input(shape=np.shape(img)))
    model_fm = tf.keras.Model(inputs=model.input, outputs=[model.output, last_conv_layer.output])
    model_out, feature_maps = model_fm.predict(np.reshape(img,(1,)+np.shape(img)), verbose=-1)
    feature_maps = np.squeeze(feature_maps)
    model_out = np.squeeze(model_out)
    weights = model.layers[-1].weights[0]
    max_idx = np.argmax( model_out )
    winning_weights = weights[:, max_idx]
    CAM = np.sum(feature_maps * winning_weights, axis=2)
    heatmap = cv2.resize(CAM, (img.shape[1], img.shape[0]))
    return heatmap



def grad_cam(img, model, class_idx=None):
    """
    Parameters
    ----------
    img : np.array (H, W, C) o (H, W)
    model : modello Keras/TensorFlow con predict()
    class_idx : integer, optional
        indice della classe predetta. The default is None.

    Returns
    -------
    heatmap : importanza per pixel

    """
    if len(img.shape) == 2:
        img = np.expand_dims(img, -1)

    img_tensor = tf.convert_to_tensor(np.expand_dims(img, 0), dtype=tf.float32) 

    last_conv_layer_name = [layer.name for layer in model.layers if 'conv' in layer.name][-1]
    last_conv_layer = model.get_layer(last_conv_layer_name)

    model_fm = tf.keras.Model(inputs=model.input, outputs=[model.output, last_conv_layer.output])

    with tf.GradientTape() as tape:
        preds, conv_outputs = model_fm(img_tensor, verbose=-1)
        if class_idx is None:
            class_idx = tf.argmax(preds[0])
        loss = preds[0, class_idx]

    grads = tape.gradient(loss, conv_outputs)  

    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]  
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    
    heatmap = cv2.resize(heatmap.numpy(), (img.shape[1], img.shape[0]))

    return heatmap



def lime(img, model, num_samples=1000, num_segments=50,
               compactness=10, sigma=0.25, class_idx=None, random_state=42):
    """
    Implementazione LIME per immagini. Ribeiro et al. (2016), utilizzando segmentazione SLIC,
    kernel esponenziale di prossimità e regressione lineare pesata (Ridge)

    Parameters
    ----------
    img : np.array (H, W, C) o (H, W)
    model : modello Keras/TensorFlow con predict()
    num_samples : numero di perturbazioni
    num_segments : numero di superpixel SLIC
    compactness : parametro SLIC
    sigma : larghezza kernel di prossimità
    class_idx : classe target (se None usa argmax)
    random_state : seed

    Returns
    -------
    heatmap : importanza per pixel
    superpixel_weights : peso per ogni superpixel
    segments : mappa superpixel
    """

    rng = rng = np.random.default_rng(random_state)

    if len(img.shape) == 2:
        img = gray2rgb(img)

    img = img.astype(np.float32)
    H, W, C = img.shape

    segments = slic(img, n_segments=num_segments,
                    compactness=compactness,
                    start_label=0)

    num_superpixels = np.unique(segments).shape[0]
    num_samples = max(num_samples, 100)
    original_pred = model.predict(img[np.newaxis, ...], verbose=0)[0]

    if class_idx is None:
        class_idx = np.argmax(original_pred)

    perturbations = rng.integers(0, 2, size=(num_samples, num_superpixels))
    perturbations[0, :] = 1

    perturbed_images = []

    for mask in perturbations:
        temp = img.copy()
        for sp in range(num_superpixels):
            if mask[sp] == 0:
                temp[segments == sp] = 0
        perturbed_images.append(temp)

    perturbed_images = np.array(perturbed_images)

    preds = model.predict(perturbed_images, verbose=0)
    target_preds = preds[:, class_idx]

    distances = pairwise_distances(
        perturbations,
        perturbations[0].reshape(1, -1),
        metric="cosine"
    ).ravel()

    kernel_width = sigma * np.sqrt(num_superpixels)
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(perturbations, target_preds, sample_weight=weights)

    superpixel_weights = reg.coef_

    heatmap = np.zeros((H, W))
    for sp, weight in enumerate(superpixel_weights):
        heatmap[segments == sp] = weight


    return heatmap, superpixel_weights, segments



def shap_map(img, model, background, class_idx=None):
    """
    Parameters
    ----------
    img : np.array (H, W, C) o (H, W)
    model : modello Keras/TensorFlow con predict()
    background : subset del train_set
    class_idx : integer, optional
        indice della classe predetta. The default is None.


    Returns
    -------
    shap_map_signed : importanza per pixel

    """
    warnings.filterwarnings("ignore", category=UserWarning)
    if img.ndim == 2:
        img = img[..., np.newaxis]

    img_tensor = img[np.newaxis, ...].astype(np.float32)
    background = background.astype(np.float32)

    if class_idx is None:
        preds = model.predict(img_tensor, verbose=0)
        class_idx = int(np.argmax(preds[0]))

    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(img_tensor)

    if isinstance(shap_values, list):
        shap_img = shap_values[class_idx][0]
    else:
        shap_img = shap_values[0][..., class_idx]

    if shap_img.ndim == 3:
        shap_map_signed = np.mean(shap_img, axis=-1)
    else:
        shap_map_signed = shap_img

    #max_abs = np.max(np.abs(shap_map_signed))
    #shap_map_vis = shap_map_signed / (max_abs + 1e-8)

    return shap_map_signed



def plot_heatmap(img, heatmap, title, opacity=0.4, signed=False):
    """
    Parameters
    ----------
    img : np.array (H, W, C) o (H, W).
    heatmap : (H,W) pixel-level
    title : stringa del titolo
    opacity : integer, optional
        opacità dell'overlay img e heatmap. The default is 0.4.
    signed : bool, optional
        discrimina se la heatmap è a valori positivi o ha anche valori negativi.
        The default is False.

    Returns
    -------
    None.

    """
    

    img = np.squeeze(img)

    if heatmap.shape != img.shape[:2]:
        heatmap = resize(
            heatmap,
            img.shape[:2],
            mode='reflect',
            anti_aliasing=True
        )

    # Normalizzazione
    if signed:
        max_abs = np.max(np.abs(heatmap))
        if max_abs > 0:
            heatmap = heatmap / max_abs
        cmap = "seismic"  # rosso=positivo, blu=negativo
        vmin, vmax = -1, 1
    else:
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)
        cmap = "jet"
        vmin, vmax = 0, 1

    plt.figure(figsize=(8, 10))
    plt.title(title + "\n")
    plt.axis("off")
    gs = gridspec.GridSpec(2, 2, height_ratios=[2, 3], wspace=0)

    # Originale
    plt.subplot(gs[0, 0])
    if len(img.shape) == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(img)
    plt.axis("off")
    plt.title("Originale")

    # Heatmap
    plt.subplot(gs[0, 1])
    plt.imshow(heatmap, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.axis("off")
    plt.title("Heatmap")

    # Overlay
    plt.subplot(gs[1, :])
    if len(img.shape) == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(img)

    plt.imshow(heatmap, cmap=cmap, alpha=opacity, vmin=vmin, vmax=vmax)
    plt.axis("off")
    plt.title("Overlay")

    plt.tight_layout()
    plt.show()



def deletion_metric(img, heatmap, model, class_idx=None, steps=100, mask="black", verbose=0):
    
    """
    Rimuovi progressivamente i pixel più importanti (in base alla heatmap) e 
    misuri il calo della confidenza del modello
    L’AUC della curva misura la qualità della spiegazione (minore è migliore)
    
    img           : (H, W, C)
    heatmap       : (H,W) pixel-level 
    model         : Keras model
    class_idx     : indice classe target; se None usa predizione
    steps         : numero di step per rimuovere pixel/superpixel
    mask          : 'black', 'white', 'blur'
    
    Output:
        auc_score : AUC della curva di Deletion
        scores    : array confidenza passo-passo
    """
    H, W, C = img.shape
    if mask == "black":
        baseline = np.zeros_like(img)
    elif mask == "white":
        baseline = np.ones_like(img)
    elif mask == "blur":
        k = int(min(H, W) * 0.1)
        k = k + 1 if k % 2 == 0 else max(k, 7)
        baseline = cv2.GaussianBlur(img, (k, k), 0)
    else:
        raise ValueError("base must be 'black', 'white', or 'blur'")
        
    
    order = np.argsort(heatmap.flatten())[::-1]
   
    if class_idx is None:
        preds = model.predict(img[np.newaxis], verbose=0)
        class_idx = np.argmax(preds[0])

    current = img.copy()
    flat_base = baseline.reshape(-1, C)

    scores = [model.predict(img[np.newaxis], verbose=0)[0, class_idx]]
    step = max(1, len(order) // steps)

    for i in range(0, len(order), step):
        idx = order[i:i+step]
        current.reshape(-1, C)[idx] = flat_base[idx]
        inp = current[np.newaxis]
        score = model.predict(inp, verbose=0)[0, class_idx]
        scores.append(score)
        if verbose>0:
            plt.imshow(inp[0,:])
            plt.show()

    x = np.linspace(0, 1, len(scores))
    auc_score = np.trapezoid(scores, x)
    return auc_score, np.array(scores)



def insertion_metric(img, heatmap, model, class_idx=None, steps=100, base="black", verbose=0):
    """
    Aggiungi progressivamente i pixel più importanti (in base alla heatmap) partendo da una baseline
    e misura l'aumento della confidenza del modello.
    L’AUC della curva misura la qualità della spiegazione (maggiore è migliore)
    
    img           : (H, W, C), valori in [0,1]
    heatmap       : (H,W)  
    model         : Keras model
    class_idx     : indice classe target; se None usa predizione
    steps         : numero di step per inserire pixel/superpixel
    base          : 'black', 'white', 'blur' (immagine iniziale)
    
    Output:
        auc_score : AUC della curva di Insertion
        scores    : array confidenza passo-passo
    """

    H, W, C = img.shape

    # baseline iniziale
    if base == "black":
        current = np.zeros_like(img)
    elif base == "white":
        current = np.ones_like(img)
    elif base == "blur":
        k = int(min(H, W) * 0.1)
        k = k + 1 if k % 2 == 0 else max(k, 7)
        current = cv2.GaussianBlur(img, (k, k), 0)
    else:
        raise ValueError("base must be 'black', 'white', or 'blur'")

    
    
    order = np.argsort(heatmap.flatten())[::-1]
    
    if class_idx is None:
        preds = model.predict(img[np.newaxis], verbose=0)
        class_idx = np.argmax(preds[0])

    flat_img = img.reshape(-1, C)
    
    if current.ndim == 2:
        current = current[..., np.newaxis]

    scores = [model.predict(current[np.newaxis], verbose=0)[0, class_idx]]
    step = max(1, len(order) // steps)

    for i in range(0, len(order), step):
        idx = order[i:i+step]
        current.reshape(-1, C)[idx] = flat_img[idx]
        inp = current[np.newaxis]
        score = model.predict(inp, verbose=0)[0, class_idx]
        scores.append(score)
        if verbose>0:
            plt.imshow(inp[0,:])
            plt.show()

    x = np.linspace(0, 1, len(scores))
    auc_score = np.trapezoid(scores, x)
    return auc_score, np.array(scores)



def infidelity_metric(img, heatmap, model, class_idx=None, n_perturb=500,
    perturb_type="superpixel",   # "gaussian" or "superpixel"
    noise_std=0.1,
    n_segments=20,
    mask_prob=0.5,
    baseline="zero",             # "zero" or "mean"
    batch_size=32
):
    """
    Infidelity metric (Yeh et al., 2019 )

    Supports:
    - β scaling (scale invariant)
    - Gaussian additive noise
    - Superpixel masking perturbations
    - Batch prediction (efficient)
    """
    rng = np.random.default_rng(42)
    img = img.astype(np.float32)
    H, W, C = img.shape

    if class_idx is None:
        preds = model.predict(img[np.newaxis], verbose=0)[0]
        class_idx = np.argmax(preds)

    f_x = model.predict(img[np.newaxis], verbose=0)[0, class_idx]

    phi = heatmap.astype(np.float64)

    if phi.ndim == 2:
        phi = np.repeat(phi[..., None], C, axis=2)

    deltas = []
    perturbed_images = []

    if perturb_type == "gaussian":

        for _ in range(n_perturb):
            delta = rng.normal(0, noise_std, size=img.shape)
            x_ptb = rng.clip(img + delta, 0, 1)

            deltas.append(delta)
            perturbed_images.append(x_ptb)

    elif perturb_type == "superpixel":

        segments = slic(img, n_segments=n_segments, compactness=10, start_label=0)

        if baseline == "zero":
            base_value = 0.0
        elif baseline == "mean":
            base_value = np.mean(img, axis=(0, 1), keepdims=True)
        else:
            raise ValueError("baseline must be 'zero' or 'mean'")

        for _ in range(n_perturb):
            mask = rng.random(n_segments) < mask_prob
            delta = np.zeros_like(img)
            x_ptb = img.copy()

            for seg_id in range(n_segments):
                if mask[seg_id]:
                    seg_mask = segments == seg_id
                    delta[seg_mask] = img[seg_mask] - base_value
                    x_ptb[seg_mask] = base_value

            deltas.append(delta)
            perturbed_images.append(x_ptb)

    else:
        raise ValueError("perturb_type must be 'gaussian' or 'superpixel'")

    deltas = np.array(deltas)
    perturbed_images = np.array(perturbed_images)

    preds_ptb = []

    for i in range(0, n_perturb, batch_size):
        batch = perturbed_images[i:i+batch_size]
        p = model.predict(batch, verbose=0)[:, class_idx]
        preds_ptb.append(p)

    preds_ptb = np.concatenate(preds_ptb)

    pdt_diffs = preds_ptb - f_x

    
    # Explanation term φ^T δ
    explanation_terms = np.sum(phi * deltas, axis=(1, 2, 3))

    # β scaling 
    denom = np.mean(explanation_terms ** 2)
    if denom > 1e-12:
        beta = np.mean(pdt_diffs * explanation_terms) / denom
    else:
        beta = 0.0

    explanation_scaled = beta * explanation_terms
    infidelity = np.mean((pdt_diffs - explanation_scaled) ** 2)

    return float(infidelity)



def sensitivity_n_metric(img, heatmap, model, explain_fn,  class_idx=None, alpha=0.1,
                         n_perturb=20, noise_std=0.1, superpixel_map=None, background=None):
    """
    Misura la stabilità della heatmap sotto perturbazioni casuali di n feature.
    Minore è Sensitivity → maggiore è la stabilità della spiegazione.

    img            : (H, W, C) valori in [0,1]
    heatmap        : (H,W) pixel-level
                     oppure superpixel-level coerente con superpixel_map
    model          : modello Keras
    explain_fn     : funzione che genera la heatmap (img, model) o 
                     (img, model, background) per shap
    class_idx      : classe target; se None usa predizione
    alpha          : percentuale di feature perturbate per iterazione
    n_perturb      : numero perturbazioni Monte Carlo
    noise_std      : deviazione standard del rumore
    superpixel_map : per LIME

    Output:
        sensitivity : media delle variazioni L2 normalizzate [0,2]
        stability   : 1/sensitivity,  maggiore è migliore
    """
    rng = np.random.default_rng(42)
    H, W, C = img.shape

    if class_idx is None:
        preds = model.predict(img[np.newaxis], verbose=0)[0]
        class_idx = np.argmax(preds)

    orig_heatmap = heatmap.copy()
    sens = []

    for _ in range(n_perturb):
        x_perturbed = img.copy()
        total = H * W
        k = int(alpha * total)
        idx = rng.choice(total, k, replace=False)
        mask = np.zeros(total)
        mask[idx] = 1
        mask = mask.reshape(H, W, 1)
        noise = rng.normal(0, noise_std, size=(H, W, C))
        x_perturbed = np.clip(x_perturbed + mask * noise, 0, 1)
        if class_idx == -1: #cam
            new_heatmap = explain_fn(x_perturbed, model)
        else:
            if background is not None: #shap
                new_heatmap = explain_fn(x_perturbed, model, background, class_idx=class_idx)
            else:
                if superpixel_map is None: #grad_cam
                    new_heatmap = explain_fn(x_perturbed, model, class_idx=class_idx)
                else: #lime
                    new_heatmap = explain_fn(x_perturbed, model, class_idx=class_idx)[0]
                    

        h1 = orig_heatmap / (np.linalg.norm(orig_heatmap) + 1e-8)
        h2 = new_heatmap / (np.linalg.norm(new_heatmap) + 1e-8)

        diff = np.linalg.norm(h1 - h2)
        sens.append(diff)

    sensitivity = np.mean(sens)
    stability = 1.0 / (sensitivity + 1e-8)

    return sensitivity, stability



def randomization_test(img, model, heatmap, explain_fn, class_idx=None, mode="cascade", background=None):
    """
    Model Parameter Randomization Test (Adebayo, 2018).

    Randomizza progressivamente i layer del modello e misura
    la correlazione tra heatmap originale e heatmap randomizzata.

    la correlazione è un valore tra [-1,1] che misura la 
    resistenza alla randomizzazione, 


    img        : (H, W, C) valori in [0,1]
    model      : modello Keras
    explain_fn : funzione che genera la heatmap (img, model, class_idx)
    class_idx  : classe target; se None usa predizione
    mode       : "cascade" (randomizza cumulativamente)
                 "independent" (un layer alla volta)

    Output:
        auc : auc della lista correlazioni Spearman per layer
    """
    rng = np.random.default_rng(42)
    if class_idx is None:
        preds = model.predict(img[np.newaxis], verbose=0)[0]
        class_idx = np.argmax(preds)
        
    original_heatmap=heatmap
    original_flat = original_heatmap.flatten()
    
    model_copy = tf.keras.models.clone_model(model)
    model_copy.set_weights(model.get_weights())

    layers = [l for l in model_copy.layers if len(l.get_weights()) > 0
        and not isinstance(l, tf.keras.layers.BatchNormalization)
        and not isinstance(l, tf.keras.layers.LayerNormalization)]
    correlations = []
    if mode == "cascade":
        correlations.append(spearmanr(original_flat, original_flat)[0])

    for layer in reversed(layers):
        if mode == "independent":
            model_copy.set_weights(model.get_weights())

        # Randomizza pesi
        weights = layer.get_weights()
        new_weights = [w + rng.normal(0, np.std(w), w.shape) for w in weights]
        layer.set_weights(new_weights)

        # Nuova heatmap
        if background is not None:
            new_heatmap = explain_fn(img, model_copy, background, class_idx=class_idx)
        else:
            if class_idx == -1:
                new_heatmap = explain_fn(img, model_copy)
            else:
                new_heatmap = explain_fn(img, model_copy, class_idx=class_idx)
        if isinstance(new_heatmap, tuple):
            new_heatmap = new_heatmap[0]

        new_flat = new_heatmap.flatten()

        # Spearman
        if (np.any(np.isnan(new_flat)) or np.any(np.isnan(original_flat)) or
            np.std(new_flat) < 1e-8 or np.std(original_flat) < 1e-8):
            rho = 0.0
        else:
            rho, _ = spearmanr(original_flat, new_flat)
        correlations.append(rho)
    if mode == "independent":
        score = np.mean(correlations) 
    if mode == "cascade":
        score = np.trapezoid(correlations, dx=1/len(correlations))

    return score, correlations



def concentration_metric(heatmap, threshold_ratio=0.2, eps=1e-8):
    """
    - Entropia, Misura la distribuzione dell’importanza tra tutti i pixel
    - Percentuale di pixel salienti, significativi
    - Gini index, Misura la disuguaglianza della distribuzione dei valori
      catturando la concentrazione relativa dei valori
      

    heatmap        : (H,W) o (P_h,P_w)
    threshold_ratio: soglia relativa per pixel salienti
    eps            : stabilizzatore numerico

    Output:
        concentration : valore scalare in [0,1], maggiore = più concetrata (meno sparsa)
    """

    # normalizzazione heatmap
    h = np.abs(heatmap).flatten()
    if np.sum(h) < eps:  # heatmap nulla
        return 0.0

    h_norm = h / (np.sum(h) + eps)

    # Entropia
    entropy = -np.sum(h_norm * np.log(h_norm + eps))
    entropy_norm = 1 - (entropy / np.log(len(h)))  

    
    # Salient pixels
    threshold = threshold_ratio * np.max(h)
    salient_ratio = np.sum(h >= threshold) / len(h)
    salient_norm = 1 - salient_ratio  
    
    
    # Gini
    h_sorted = np.sort(h + eps)
    n = len(h_sorted)
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * h_sorted) / (n * np.sum(h_sorted))) - (n + 1) / n  

    concentration=np.mean([entropy_norm, salient_norm, gini])
    #return entropy_norm, salient_norm, gini
    return concentration



def evaluate_xai_methods(test_set, model, background, methods=None, metrics=None, verbose=1):
    """
    Valuta le metriche XAI per un set di immagini e un modello.
    
    Parametri
    ----------
    test_set : lista di immagini (H,W,C)
    model : modello Keras
    background : background per shap
    methods : lista di metodi da valutare ["cam","gradcam","lime","shap"] o None per tutti
    metrics : lista di metriche da calcolare ["Deletion","Insertion","Infidelity","Sensibility",
                                              "Correlation","Concentration"] o None per tutte
    
    Returns
    -------
    results : dizionario con metriche aggregate media/std per ogni metodo
    """
    
    all_methods = ["cam", "gradcam", "lime", "shap"]
    all_metrics = ["Deletion", "Insertion", "Infidelity", "Sensibility", "Correlation", "Concentration"]
    
    if methods is None:
        methods = all_methods
    if metrics is None:
        metrics = all_metrics

    results = {}
    
    # Inizializza dizionari per ogni metodo e metrica richiesta
    scores = {m: {} for m in methods}
    for m in methods:
        if "Deletion" in metrics:
            scores[m]["Deletion"] = []
        if "Insertion" in metrics:
            scores[m]["Insertion"] = []
        if "Infidelity" in metrics:
            scores[m]["Infidelity"] = []
        if "Sensibility" in metrics:
            scores[m]["Sensibility"] = []
        if "Correlation" in metrics:
            scores[m]["Correlation"] = []
        if "Concentration" in metrics:
            scores[m]["Concentration"] = []
    
    if verbose == 1:
        print("_"*(len(test_set)*len(methods)))
    
    for i, img in enumerate(test_set):
        preds = model.predict(img[np.newaxis], verbose=0)
        class_idx = np.argmax(preds[0])

        # Calcolo heatmap per tutti i metodi disponibili
        heatmaps = {}
        if "cam" in methods:
            heatmaps["cam"] = cam(img, model)
        if "gradcam" in methods:
            heatmaps["gradcam"] = grad_cam(img, model)
        if "lime" in methods:
            heatmaps["lime"], superpixel_weights, segments = lime(img, model, num_samples=200)
        if "shap" in methods:
            heatmaps["shap"] = shap_map(img, model, background=background)
        
        for method in methods:
            heatmap = heatmaps[method]
            if verbose == 1:
                print("█", end="")
            

            # Deletion / Insertion
            if "Deletion" in metrics or "Insertion" in metrics:
                auc_del, auc_ins = 0, 0
                bgs = {"blur", "black", "white"}
                
                for bg in bgs:
                    if "Deletion" in metrics:
                        auc_del += deletion_metric(img, heatmap, model, class_idx=class_idx,
                                                      steps=100, mask=bg)[0]
                    if "Insertion" in metrics:
                        auc_ins += insertion_metric(img, heatmap, model, class_idx=class_idx,
                                                        steps=100, base=bg)[0]
                if "Deletion" in metrics:
                    scores[method]["Deletion"].append(auc_del/3)
                if "Insertion" in metrics:
                    scores[method]["Insertion"].append(auc_ins/3)
            
            # Infidelity
            if "Infidelity" in metrics:
                inf = infidelity_metric(img, heatmap, model, class_idx=class_idx)
                scores[method]["Infidelity"].append(inf)
            
            # Sensibility
            if "Sensibility" in metrics:
                if method == "cam":
                    sen = sensitivity_n_metric(img, heatmap, model, cam, class_idx=-1)[0]
                elif method == "gradcam":
                    sen = sensitivity_n_metric(img, heatmap, model, grad_cam, class_idx=class_idx)[0]
                elif method == "lime":
                    sen = sensitivity_n_metric(img, heatmap, model, lime, superpixel_map=segments, class_idx=class_idx)[0] #
                elif method == "shap":
                    sen = sensitivity_n_metric(img, heatmap, model, shap_map, background=background, class_idx=class_idx)[0]
                scores[method]["Sensibility"].append(sen)
            
            # Correlation (randomization test)
            if "Correlation" in metrics:
                if method == "cam":
                    ind = randomization_test(img, model, heatmap, cam, class_idx=-1)[0]
                elif method == "gradcam":
                    ind = randomization_test(img, model, heatmap, grad_cam, class_idx=class_idx)[0]
                elif method == "lime":
                    ind = randomization_test(img, model, heatmap, lime, class_idx=class_idx)[0]
                elif method == "shap":
                    ind = randomization_test(img, model, heatmap, shap_map, background=background, class_idx=class_idx)[0]
                scores[method]["Correlation"].append(ind)
            
            # Concentration
            if "Concentration" in metrics:
                conc = concentration_metric(heatmap)
                scores[method]["Concentration"].append(conc)
            
            if verbose > 1:
                print("\n%d/%d, %s:\t" %(i+1,len(test_set), method[:5]), end="")
                for metric in metrics:
                    print(metric[:5],":\t", f"{scores[method][metric][i]:.3f}  ", end="")
                    
        if verbose > 1:
            print("\n-------------", "---------------"*len(metrics), end="", sep="")
    # Aggregazione media e std
    for method in methods:
        results[method] = {}
        for metric in metrics:
            results[method][f"{metric}"] = [np.mean(scores[method][metric]),
                                            np.std(scores[method][metric])]
    
    return results



def plot_results_table(results):

    methods = list(results.keys())
    metrics = list(next(iter(results.values())).keys())

    cell_text = []
    for metric in metrics:
        row_cells = []
        for method in methods:
            mean, std = results[method][metric]
            row_cells.append(f"{mean:.3f} ± {std:.3f}")
        cell_text.append(row_cells)

    fig, ax = plt.subplots(figsize=(len(methods)*1.5, len(metrics)*0.6))
    ax.axis('off')

    table = ax.table(
        cellText=cell_text,
        rowLabels=metrics,   
        colLabels=methods,   
        loc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)

    plt.show()



def scale_results(results):
    results_scaled = {}

    for i, method in enumerate(results.keys()):
        results_scaled[method] = {}

        # Deletion (minore è meglio → invertita)
        if "Deletion" in results[method]:
            results_scaled[method]["Deletion_s"] = [
                1 - results[method]["Deletion"][0],
                results[method]["Deletion"][1]
            ]

        # Insertion (maggiore è meglio → invariata)
        if "Insertion" in results[method]:
            results_scaled[method]["Insertion"] = results[method]["Insertion"]

        # Infidelity (minore è meglio → invertita)
        if "Infidelity" in results[method]:
            results_scaled[method]["Infidelity_s"] = [
                1 - results[method]["Infidelity"][0],
                results[method]["Infidelity"][1]
            ]

        # Sensibility (minore è meglio → invertita e compressa)
        if "Sensibility" in results[method]:
            results_scaled[method]["Sensibility_s"] = [
                1 - (results[method]["Sensibility"][0] / 2),
                results[method]["Sensibility"][1] / 2
            ]

        # Correlation (|corr| minore è meglio → 1 - |corr|)
        if "Correlation" in results[method]:
            results_scaled[method]["Correlation_s"] = [
                1 - abs(results[method]["Correlation"][0]),
                results[method]["Correlation"][1]
            ]

        # Concentration (maggiore è meglio → invariata)
        if "Concentration" in results[method]:
            results_scaled[method]["Concentration"] = results[method]["Concentration"]

    return results_scaled



def plot_results_bar(results):
    methods = list(results.keys())
    metrics = list(next(iter(results.values())).keys())
    x = np.arange(len(metrics))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12,6))

    for i, method in enumerate(methods):
        means = [results[method][metric][0] for metric in metrics]
        stds  = [results[method][metric][1] for metric in metrics]
        ax.bar(x + i*width, means, width, yerr=stds, capsize=4, label=method)

    ax.set_xticks(x + width*(len(methods)-1)/2)
    ax.set_xticklabels(metrics)
    ax.set_ylabel('Valori medi ± std')
    ax.set_title('Confronto delle metriche sui metodi XAI')
    ax.legend()
    plt.tight_layout()
    plt.show()



def plot_results_radar(results):
    methods = list(results.keys())
    metrics = list(next(iter(results.values())).keys())
    num_metrics = len(metrics)
    angles = [n / float(num_metrics) * 2 * pi for n in range(num_metrics)]
    angles += angles[:1]  # chiude il cerchio

    fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))
    for method in methods:
        values = [results[method][m][0] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, label=method)
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    plt.legend(loc='upper right')
    plt.title("Profilo XAI dei metodi")
    plt.show()
    


def plot_xai_curve2(img, model, background, methods=None, metrics=None):

    all_methods = ["CAM", "GradCAM", "LIME", "SHAP"]
    all_metrics = ["Deletion", "Insertion", "Correlation"]

    if methods is None:
        methods = all_methods
    else:
        methods = [m for m in methods if m in all_methods]

    if metrics is None:
        metrics = all_metrics
    else:
        metrics = [m for m in metrics if m in all_metrics]

    pred = model.predict(np.expand_dims(img, axis=0), verbose=0)
    class_ind = np.argmax(pred[0])

    heatmaps = {}
    if "CAM" in methods:
        heatmaps["CAM"] = cam(img, model)
    if "GradCAM" in methods:
        heatmaps["GradCAM"] = grad_cam(img, model, class_idx=class_ind)
    if "LIME" in methods:
        heatmaps["LIME"], _, _ = lime(img, model, class_idx=class_ind)
    if "SHAP" in methods:
        heatmaps["SHAP"] = shap_map(img, model, background=background, class_idx=class_ind)

    results = {}

    for method, heatmap in heatmaps.items():

        results[method] = {}

        if "Deletion" in metrics:
            del_auc, del_curve = deletion_metric(img, heatmap, model, class_idx=class_ind, mask="black", verbose=0)
            results[method]["del_auc"] = del_auc
            results[method]["del_curve"] = del_curve


        if "Insertion" in metrics:
            ins_auc, ins_curve = insertion_metric(img, heatmap, model, class_idx=class_ind, verbose=0)
            results[method]["ins_auc"] = ins_auc
            results[method]["ins_curve"] = ins_curve

        if "Correlation" in metrics:
            if method == "CAM":
                corr_auc, corr_curve = randomization_test(img, model, heatmap, cam, class_idx=-1)
            elif method == "GradCAM":
                corr_auc, corr_curve = randomization_test(img, model, heatmap, grad_cam)
            elif method == "LIME":
                corr_auc, corr_curve = randomization_test(img, model, heatmap, lime)
            elif method == "SHAP":
                corr_auc, corr_curve = randomization_test(img, model, heatmap, shap_map, background=background)

            results[method]["corr_auc"] = corr_auc
            results[method]["corr_curve"] = corr_curve

    methods_list = list(results.keys())
    n_methods = len(methods_list)
    n_metrics = len(metrics)

    fig, axes = plt.subplots(
        n_methods,
        1 + n_metrics,
        figsize=(4*(1+n_metrics), 4*n_methods),
        constrained_layout=True)

    if n_methods == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, method in enumerate(methods_list):

        heatmap = heatmaps[method]

        ax0 = axes[i, 0]
        ax0.imshow(img)
        ax0.imshow(heatmap, cmap="jet", alpha=0.2)
        ax0.set_title("Overlay")
        ax0.set_ylabel(method)
        ax0.axis("off")

        col = 1

        if "Deletion" in metrics:
            ax = axes[i, col]
            ax.plot(results[method]["del_curve"])
            ax.set_title(f"Deletion AUC={results[method]['del_auc']:.3f}")
            ax.set_xlabel("Fraction removed")
            ax.set_ylabel("Confidence")
            ax.grid(True)
            col += 1

        if "Insertion" in metrics:
            ax = axes[i, col]
            ax.plot(results[method]["ins_curve"])
            ax.set_title(f"Insertion AUC={results[method]['ins_auc']:.3f}")
            ax.set_xlabel("Fraction inserted")
            ax.set_ylabel("Confidence")
            ax.grid(True)
            col += 1

        if "Correlation" in metrics:
            ax = axes[i, col]
            ax.plot(results[method]["corr_curve"])
            ax.set_title(f"Correlation={results[method]['corr_auc']:.3f}")
            ax.set_xlabel("Perturbed layer")
            ax.set_ylabel("Spearman ρ")
            ax.set_ylim(-1, 1)
            ax.grid(True)

    plt.show()

    return results


def plot_xai_deletion_masks(img, model, background=None, methods=None):
    all_methods = ["CAM", "GradCAM", "LIME", "SHAP"]
    masks = ["black", "blur", "white"]
    if methods is None:
        methods = all_methods
    else:
        methods = [m for m in methods if m in all_methods]
    pred = model.predict(np.expand_dims(img, axis=0), verbose=0)
    class_ind = np.argmax(pred[0])
    heatmaps = {}
    if "CAM" in methods:
        heatmaps["CAM"] = cam(img, model)
    if "GradCAM" in methods:
        heatmaps["GradCAM"] = grad_cam(img, model, class_idx=class_ind)
    if "LIME" in methods:
        heatmaps["LIME"], _, _ = lime(img, model, class_idx=class_ind)
    if "SHAP" in methods:
        heatmaps["SHAP"] = shap_map(img, model, background=background, class_idx=class_ind)
    results = {}
    for method, heatmap in heatmaps.items():
        results[method] = {}
        for mask in masks:
            del_auc, del_curve = deletion_metric(img, heatmap, model,
                class_idx=class_ind, mask=mask, verbose=0)
            results[method][mask] = {"auc": del_auc, "curve": del_curve}
    methods_list = list(results.keys())
    n_methods = len(methods_list)
    fig, axes = plt.subplots(n_methods, 1 + len(masks),
        figsize=(4*(1+len(masks)), 4*n_methods),
        constrained_layout=True)
    if n_methods == 1:
        axes = np.expand_dims(axes, axis=0)
    for i, method in enumerate(methods_list):
        heatmap = heatmaps[method]
        ax0 = axes[i, 0]
        ax0.imshow(img)
        ax0.imshow(heatmap, cmap="jet", alpha=0.3)
        ax0.set_title("Overlay")
        ax0.set_ylabel(method)
        ax0.axis("off")
        for j, mask in enumerate(masks):
            ax = axes[i, j+1]
            curve = results[method][mask]["curve"]
            auc = results[method][mask]["auc"]
            ax.plot(curve)
            ax.set_title(f"Deletion ({mask})\nAUC={auc:.3f}")
            ax.set_xlabel("Fraction removed")
            ax.set_ylabel("Confidence")
            ax.grid(True)
    plt.show()
    return results


def plot_xai_insertion_masks(img, model, background=None, methods=None):
    all_methods = ["CAM", "GradCAM", "LIME", "SHAP"]
    bases = ["black", "blur", "white"]
    if methods is None:
        methods = all_methods
    else:
        methods = [m for m in methods if m in all_methods]
    pred = model.predict(np.expand_dims(img, axis=0), verbose=0)
    class_ind = np.argmax(pred[0])
    heatmaps = {}
    if "CAM" in methods:
        heatmaps["CAM"] = cam(img, model)
    if "GradCAM" in methods:
        heatmaps["GradCAM"] = grad_cam(img, model, class_idx=class_ind)
    if "LIME" in methods:
        heatmaps["LIME"], _, _ = lime(img, model, class_idx=class_ind)
    if "SHAP" in methods:
        heatmaps["SHAP"] = shap_map(img, model, background=background, class_idx=class_ind)
    results = {}
    for method, heatmap in heatmaps.items():
        results[method] = {}
        for base in bases:
            ins_auc, ins_curve = insertion_metric(img, heatmap, model,
                class_idx=class_ind, base=base, verbose=0)
            results[method][base] = {"auc": ins_auc, "curve": ins_curve}
    methods_list = list(results.keys())
    n_methods = len(methods_list)
    fig, axes = plt.subplots(n_methods, 1 + len(bases),
        figsize=(4*(1+len(bases)), 4*n_methods),
        constrained_layout=True)
    if n_methods == 1:
        axes = np.expand_dims(axes, axis=0)
    for i, method in enumerate(methods_list):
        heatmap = heatmaps[method]
        ax0 = axes[i, 0]
        ax0.imshow(img)
        ax0.imshow(heatmap, cmap="jet", alpha=0.3)
        ax0.set_title("Overlay")
        ax0.set_ylabel(method)
        ax0.axis("off")
        for j, mask in enumerate(bases):
            ax = axes[i, j+1]
            curve = results[method][mask]["curve"]
            auc = results[method][mask]["auc"]
            ax.plot(curve)
            ax.set_title(f"Insertion ({mask})\nAUC={auc:.3f}")
            ax.set_xlabel("Fraction inserted")
            ax.set_ylabel("Confidence")
            ax.grid(True)
    plt.show()
    return results