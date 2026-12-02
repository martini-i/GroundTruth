package app.groundtruth.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import app.groundtruth.data.Band
import app.groundtruth.data.Prediction
import app.groundtruth.ui.theme.bands
import kotlin.math.roundToInt

/**
 * The model's actual call, in the band it belongs to.
 *
 * Renders the band's own wording rather than the server's prose string, so the
 * three cases stay visually and verbally distinct. The raw assessment text is
 * still shown underneath — it carries the indicator examples.
 */
@Composable
fun AssessmentCard(prediction: Prediction, modifier: Modifier = Modifier) {
    val palette = bands
    val (accent, container) = when (prediction.band) {
        Band.STABLE -> palette.stable to palette.stableContainer
        Band.BORDERLINE -> palette.borderline to palette.borderlineContainer
        Band.UNSTABLE -> palette.unstable to palette.unstableContainer
    }

    Column(
        modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(container)
            .border(1.dp, accent, RoundedCornerShape(14.dp))
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            "ASSESSMENT",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            prediction.band.heading,
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
            color = accent,
        )
        Text(
            prediction.band.detail,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurface,
        )
    }
}

/**
 * One scale instead of a bar per class, matching the web app. P(stable) is only
 * 1 - P(unstable), so a second bar carried no information, while the two cutoffs
 * that decide the assessment were hidden. Here the zones are the cutoffs and the
 * marker is this photo's score.
 */
@Composable
fun ScoreScale(prediction: Prediction, modifier: Modifier = Modifier) {
    val palette = bands
    val flag = prediction.threshold.toFloat()
    val high = prediction.highConfidence.toFloat()
    val score = prediction.pUnstable.coerceIn(0.0, 1.0).toFloat()

    Column(
        modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(MaterialTheme.colorScheme.surface)
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(14.dp))
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(
                "INSTABILITY SCORE",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                "${(score * 100).roundToInt()}%",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
        }

        Box(Modifier.fillMaxWidth().height(20.dp), contentAlignment = Alignment.CenterStart) {
            Row(
                Modifier.fillMaxWidth().height(12.dp).clip(RoundedCornerShape(6.dp)),
                horizontalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                Box(Modifier.weight(flag).fillMaxHeight().background(palette.stable))
                Box(Modifier.weight(high - flag).fillMaxHeight().background(palette.borderline))
                Box(Modifier.weight(1f - high).fillMaxHeight().background(palette.unstable))
            }
            // A spacer of proportional width positions the marker without measuring.
            Row(Modifier.fillMaxWidth()) {
                if (score > 0f) Box(Modifier.weight(score))
                Box(
                    Modifier
                        .width(4.dp)
                        .height(20.dp)
                        .clip(RoundedCornerShape(2.dp))
                        .background(MaterialTheme.colorScheme.onSurface),
                )
                if (score < 1f) Box(Modifier.weight(1f - score))
            }
        }

        Row(Modifier.fillMaxWidth()) {
            ScaleLabel("Stable", flag)
            ScaleLabel("Borderline", high - flag)
            ScaleLabel("Unstable", 1f - high)
        }

        Text(
            "Flagged from ${(flag * 100).roundToInt()}%, not 50%: missing an unstable " +
                "slope costs more than a false alarm.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun RowScope.ScaleLabel(text: String, weight: Float) {
    Text(
        text,
        modifier = Modifier.weight(weight),
        textAlign = TextAlign.Center,
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

/** Non-fatal notice with an accent rail — warming, unreachable server, errors. */
@Composable
fun Notice(
    text: String,
    accent: Color,
    modifier: Modifier = Modifier,
    trailing: @Composable (() -> Unit)? = null,
) {
    Row(
        modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surface)
            .border(1.dp, accent, RoundedCornerShape(10.dp))
            .padding(horizontal = 14.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(
            text,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(1f),
        )
        trailing?.invoke()
    }
}
